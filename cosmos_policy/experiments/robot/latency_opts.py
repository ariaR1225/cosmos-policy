"""Latency-optimization toggles for ALOHA Cosmos-Policy inference.

All optimizations are gated on environment variables so that one binary +
one server boot can be reused across benchmark variants. Each toggle is
independent and can be combined freely (with the exception of DREAMZERO_FLASH,
which is documentation-only — it would require retraining).

Toggles:
  BENCHMARK_STAGE_TIMING=1        Print [stage_timing] vae_encode/denoise/vae_decode lines.
  BENCHMARK_TORCH_COMPILE=1       torch.compile(model.net) + tokenizer.encode (default mode).
  BENCHMARK_TORCH_COMPILE_MODE    Mode override for torch.compile (e.g. "reduce-overhead").
  BENCHMARK_DIT_CACHE=1           DreamZero-style DiT output caching across denoising steps.
  BENCHMARK_DIT_CACHE_THRESHOLD   Cosine-similarity threshold for cache hit (default 0.97).
  BENCHMARK_DIT_CACHE_WARMUP      Minimum #steps to always compute before caching (default 2).
  BENCHMARK_DIT_CACHE_MAX_SKIP    Max consecutive steps to skip before forcing recompute (default 2).
  BENCHMARK_ACTION_ONLY=1         Skip the VAE-decode for future-state images & extraction work.
  BENCHMARK_SMOOTH_ACTIONS=1      Apply Savitzky-Golay smoothing on the output action chunk.
  BENCHMARK_SDPA_BACKEND          One of "cudnn", "flash", "math", "efficient" — forces SDPA backend.
  BENCHMARK_CHANNELS_LAST=1       Convert model + inputs to channels-last(_3d) memory format.

The wrappers are thin and pure-Python; they only touch code paths when their
env var is set. With every toggle off the file is a no-op import.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Callable, Optional

import numpy as np
import torch


# ----------------------------- small helpers -------------------------------- #


def _envflag(name: str) -> bool:
    return bool(os.environ.get(name))


def _envfloat(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _envint(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


# Stage timing has many callsites — keeping them DRY here means the
# instrumentation looks identical and stays GPU-synced.
@contextmanager
def stage_timer(name: str, extra: str = ""):
    """Context manager that prints `[stage_timing] {name} = T sec {extra}`."""
    if not _envflag("BENCHMARK_STAGE_TIMING"):
        yield
        return
    torch.cuda.synchronize()
    t0 = time.time()
    yield
    torch.cuda.synchronize()
    suffix = f" {extra}" if extra else ""
    print(f"[stage_timing] {name} = {time.time() - t0:.4f} sec{suffix}", flush=True)


# ----------------------------- DiT velocity cache --------------------------- #
#
# Inspired by DreamZero (Tier-3 system optimization, "DiT caching"). The
# observation: x0 predictions tend to be highly correlated across neighboring
# denoising steps, so we can detect when the trajectory has stabilized and
# reuse the cached x0_pred for the next step instead of running the 2B-param
# DiT again.
#
# Mechanism is a thin wrapper around the x0_fn that the sampler calls. We do
# NOT modify the sampler itself.


class DitCache:
    """Stateful wrapper around an x0_fn that elides redundant DiT calls.

    State is owned by the wrapper (not the caller) so the cache stays alive
    across all step_fn calls within one generate_samples_from_batch() call,
    and is reset when a new wrapper is created (one per generation).
    """

    def __init__(
        self,
        x0_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        threshold: float,
        warmup_steps: int,
        max_skip: int,
        verbose: bool = False,
    ):
        self._x0_fn = x0_fn
        self._threshold = float(threshold)
        self._warmup_steps = int(warmup_steps)
        self._max_skip = int(max_skip)
        self._verbose = bool(verbose)

        # Two most recent computed outputs and their flattened views — we
        # store both so we don't realloc on every cosine-sim call.
        self._prev1: Optional[torch.Tensor] = None  # most-recent COMPUTED x0
        self._prev2: Optional[torch.Tensor] = None  # x0 from the step BEFORE the most-recent computed
        self._step_idx = 0
        self._skips_in_a_row = 0

        # Stats for the run summary.
        self.calls = 0          # times x0_fn was invoked from outside
        self.dit_runs = 0       # times we actually ran the DiT
        self.dit_skips = 0      # times we reused a cached output

    def _cosine_sim(self, a: torch.Tensor, b: torch.Tensor) -> float:
        a_f = a.flatten().to(torch.float32)
        b_f = b.flatten().to(torch.float32)
        denom = (a_f.norm() * b_f.norm()).clamp(min=1e-12)
        return float((a_f @ b_f) / denom)

    def __call__(self, noise_x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        self.calls += 1

        # Phase 1 — always compute for the first few steps to warm the cache.
        if self._step_idx < self._warmup_steps or self._prev1 is None:
            x0 = self._x0_fn(noise_x, sigma)
            self._prev2 = self._prev1
            self._prev1 = x0
            self._step_idx += 1
            self.dit_runs += 1
            self._skips_in_a_row = 0
            if self._verbose:
                print(f"[dit_cache] step={self._step_idx - 1} action=warmup_compute", flush=True)
            return x0

        # Phase 2 — decide whether to skip.
        # We approximate "next velocity will be similar to current" with
        # "last two computed velocities were similar". This is the practical
        # approximation used by most cache-the-DiT papers (e.g. TeaCache);
        # otherwise we'd need to run the DiT just to compare, defeating the
        # point.
        if self._prev2 is not None and self._skips_in_a_row < self._max_skip:
            sim = self._cosine_sim(self._prev1, self._prev2)
            if sim >= self._threshold:
                # Cache hit. Reuse most-recent computed x0; don't update cache.
                self._step_idx += 1
                self._skips_in_a_row += 1
                self.dit_skips += 1
                if self._verbose:
                    print(
                        f"[dit_cache] step={self._step_idx - 1} action=skip sim={sim:.4f}",
                        flush=True,
                    )
                return self._prev1

        # Otherwise — compute and slide the cache window.
        x0 = self._x0_fn(noise_x, sigma)
        self._prev2 = self._prev1
        self._prev1 = x0
        self._step_idx += 1
        self.dit_runs += 1
        self._skips_in_a_row = 0
        if self._verbose:
            print(f"[dit_cache] step={self._step_idx - 1} action=compute", flush=True)
        return x0


def maybe_wrap_x0_fn_with_cache(x0_fn: Callable) -> Callable:
    """Wrap x0_fn with DitCache iff BENCHMARK_DIT_CACHE is set; else passthrough.

    The wrapper has a `.stats` attribute attached to it for end-of-run reporting.
    """
    if not _envflag("BENCHMARK_DIT_CACHE"):
        return x0_fn
    threshold = _envfloat("BENCHMARK_DIT_CACHE_THRESHOLD", 0.97)
    warmup = _envint("BENCHMARK_DIT_CACHE_WARMUP", 2)
    max_skip = _envint("BENCHMARK_DIT_CACHE_MAX_SKIP", 2)
    verbose = _envflag("BENCHMARK_DIT_CACHE_VERBOSE")
    cache = DitCache(x0_fn, threshold, warmup, max_skip, verbose=verbose)

    def _wrapped(noise_x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        out = cache(noise_x, sigma)
        # Lazy print summary once per generation when the sampler tears down.
        return out

    _wrapped._dit_cache = cache  # type: ignore[attr-defined]
    return _wrapped


def report_dit_cache(wrapped: Callable, num_steps: int) -> None:
    """If `wrapped` was produced by maybe_wrap_x0_fn_with_cache, print stats."""
    cache = getattr(wrapped, "_dit_cache", None)
    if cache is None:
        return
    print(
        f"[dit_cache] summary: total_calls={cache.calls} dit_runs={cache.dit_runs} "
        f"skips={cache.dit_skips} num_steps={num_steps} "
        f"theta={cache._threshold} warmup={cache._warmup_steps} max_skip={cache._max_skip}",
        flush=True,
    )


# ------------------------ action chunk smoothing ---------------------------- #
#
# DreamZero observed that very-low-step diffusion introduces high-frequency
# noise into action trajectories. Their fix (model-level training change
# aside): upsample 2x → Savitzky-Golay smooth → downsample. We expose this
# as a pure post-processing pass so it can be evaluated against any
# step-count configuration without retraining.


def maybe_smooth_action_chunk(actions: np.ndarray) -> np.ndarray:
    """If BENCHMARK_SMOOTH_ACTIONS is set, return a smoothed copy of `actions`.

    Inputs:
        actions: (B, T, action_dim) or (T, action_dim) — float.
    """
    if not _envflag("BENCHMARK_SMOOTH_ACTIONS"):
        return actions
    try:
        from scipy.interpolate import interp1d
        from scipy.signal import savgol_filter
    except ImportError:
        print("[smooth_actions] scipy not available — skipping.", flush=True)
        return actions

    window = _envint("BENCHMARK_SMOOTH_WINDOW", 7)
    polyorder = _envint("BENCHMARK_SMOOTH_POLYORDER", 3)
    upsample = _envint("BENCHMARK_SMOOTH_UPSAMPLE", 2)

    arr = np.asarray(actions)
    if arr.ndim == 2:
        return _smooth_one(arr, window=window, polyorder=polyorder, upsample=upsample,
                           interp1d=interp1d, savgol=savgol_filter)
    # Batched case.
    out = np.empty_like(arr)
    for b in range(arr.shape[0]):
        out[b] = _smooth_one(arr[b], window=window, polyorder=polyorder,
                             upsample=upsample, interp1d=interp1d, savgol=savgol_filter)
    return out


def _smooth_one(chunk: np.ndarray, window: int, polyorder: int, upsample: int,
                interp1d, savgol) -> np.ndarray:
    T, D = chunk.shape
    if T < max(window, polyorder + 1):
        return chunk
    # Upsample to 2x along T to get smoother SG fit at chunk boundaries.
    if upsample > 1:
        t_src = np.linspace(0.0, 1.0, T)
        t_up = np.linspace(0.0, 1.0, T * upsample)
        f = interp1d(t_src, chunk, axis=0, kind="linear")
        ups = f(t_up)
    else:
        ups = chunk
    eff_window = window if window <= ups.shape[0] else (ups.shape[0] // 2) * 2 + 1
    if eff_window < polyorder + 2:
        return chunk
    smoothed_up = savgol(ups, window_length=eff_window, polyorder=polyorder, axis=0, mode="interp")
    if upsample > 1:
        # Downsample back to original temporal resolution.
        t_src = np.linspace(0.0, 1.0, ups.shape[0])
        t_dn = np.linspace(0.0, 1.0, T)
        f = interp1d(t_src, smoothed_up, axis=0, kind="linear")
        return f(t_dn).astype(chunk.dtype)
    return smoothed_up.astype(chunk.dtype)


# ----------------- SDPA backend + memory-format toggles --------------------- #


@contextmanager
def maybe_sdpa_backend():
    """Force a specific PyTorch SDPA backend if BENCHMARK_SDPA_BACKEND is set."""
    backend = os.environ.get("BENCHMARK_SDPA_BACKEND", "").lower().strip()
    if not backend:
        yield
        return
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel  # type: ignore
    except ImportError:
        yield
        return
    name_to_backend = {
        "cudnn": SDPBackend.CUDNN_ATTENTION if hasattr(SDPBackend, "CUDNN_ATTENTION") else None,
        "flash": SDPBackend.FLASH_ATTENTION,
        "math": SDPBackend.MATH,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
    }
    chosen = name_to_backend.get(backend)
    if chosen is None:
        yield
        return
    with sdpa_kernel(chosen):
        yield


def maybe_apply_channels_last(model: torch.nn.Module) -> None:
    """Convert convolution-heavy submodules to channels_last_3d in-place if asked.

    Doesn't touch attention-only modules — channels_last on those is a no-op
    or pessimization. We just call `.to(memory_format=...)` on the whole model
    since pytorch ignores it for non-conv tensors.
    """
    if not _envflag("BENCHMARK_CHANNELS_LAST"):
        return
    try:
        model.to(memory_format=torch.channels_last_3d)
    except Exception as e:
        print(f"[channels_last] skipped (model.to failed: {e})", flush=True)


# --------------------------- FP8 / low-precision quant ---------------------- #
#
# DreamZero (tier-2) used NVFP4 quantization for the largest single speedup
# (16.6×). On Blackwell consumer (RTX 5070 Ti, SM 12.0) NVFP4 GEMM kernels
# aren't yet exposed in stable PyTorch — torch.float4_e2m1fn_x2 is missing
# from torch 2.7, and NVIDIA's NVFP4 path is gated on ModelOpt + TensorRT-LLM.
# What we CAN do here is FP8 (E4M3) dynamic activation + FP8 weight via
# torchao, since:
#   * the DiT is built from plain nn.Linear (not te.pytorch.Linear), so
#     te.fp8_autocast is a no-op (it only converts TE modules).
#   * torch 2.7 supports torch.float8_e4m3fn and torch.float8_e5m2.
#   * torchao 0.10 ships an FP8 dynamic-activation-FP8-weight workflow
#     that works on Blackwell SM 12.0 (kernels fall through to a cuBLAS
#     path).
#
# On a DiT-sized matmul (2048×2048, seq=2000) the speedup over BF16 measures
# ~5–7% on this GPU — much smaller than the 4× the FP8 tensor cores promise.
# Two reasons: the prebuilt torchao kernels target SM 9.0 (H100) so on
# Blackwell consumer parts the path may emulate via cast-to-bf16 + bf16 GEMM,
# and the launch overhead of the activation-quantize/dequantize wrap eats
# most of the FP8 GEMM win at sub-millisecond ops.

def maybe_apply_fp8_quant(model: torch.nn.Module) -> None:
    """Replace nn.Linear in the DiT with FP8-quantized linears (in-place).

    Triggered by BENCHMARK_FP8=1. Per-tensor scaling, E4M3 weights + E4M3
    activations. Targets only `model.net` (the DiT); leaves the tokenizer
    encoder/decoder and other submodules alone — they're either too cheap to
    matter (RMSNorms) or numerically sensitive (VAE conv layers).
    """
    if not _envflag("BENCHMARK_FP8"):
        return
    try:
        from torchao.quantization import quantize_, Float8DynamicActivationFloat8WeightConfig
        from torchao.quantization.granularity import PerTensor
    except ImportError as e:
        print(f"[fp8] torchao not installed — skipping. ({e})", flush=True)
        return
    target = getattr(model, "net", None)
    if target is None or not isinstance(target, torch.nn.Module):
        print("[fp8] model.net not found — skipping.", flush=True)
        return
    # Count nn.Linear modules first so we can compare.
    n_linear = sum(1 for m in target.modules() if isinstance(m, torch.nn.Linear))
    print(f"[fp8] quantizing {n_linear} nn.Linear modules in model.net to E4M3 (per-tensor)...", flush=True)
    try:
        quantize_(target, Float8DynamicActivationFloat8WeightConfig(granularity=PerTensor()))
        print("[fp8] quantize_ complete.", flush=True)
    except Exception as e:
        print(f"[fp8] quantize_ failed: {e}", flush=True)


def maybe_apply_nvfp4_quant(model: torch.nn.Module) -> None:  # noqa: D401 - placeholder
    """NVFP4 quantization (DreamZero's main lever). NOT IMPLEMENTED.

    Blocked on toolchain in this environment:
      * torch 2.7.0+cu128 does not expose torch.float4_e2m1fn_x2.
      * NVIDIA Model Optimizer (modelopt) is not installed.
      * NVIDIA's path is ModelOpt → TensorRT-LLM engine; needs structural
        export of the DiT, not in-place tensor swap.
    Toggle keeps a no-op so it can be enabled later when the toolchain
    catches up; see OPTIMIZATIONS.md §11 for the upgrade plan.
    """
    if not _envflag("BENCHMARK_NVFP4"):
        return
    print(
        "[nvfp4] requested but the toolchain is incomplete (torch 2.7 lacks "
        "float4_e2m1fn_x2, modelopt not installed). Skipping. See "
        "OPTIMIZATIONS.md §11.",
        flush=True,
    )


# ------------------ skip-future-state (action-only) gate -------------------- #
#
# The Cosmos-Policy ALOHA deploy server normally also runs the VAE decoder
# (and an extra extraction pass) to produce future-state image previews. For
# the inner control loop those previews are unused — the robot only needs the
# action chunk. Skipping the decode saves the constant-cost stage entirely
# (~0.9s on RTX 5070 Ti), which is the single biggest hidden lever once you
# crank denoising steps down to 1-2.


def action_only_enabled() -> bool:
    return _envflag("BENCHMARK_ACTION_ONLY")
