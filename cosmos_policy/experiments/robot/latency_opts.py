"""DiT velocity cache for ALOHA Cosmos-Policy inference.

Inspired by DreamZero (Tier-3 system optimization, "DiT caching"). The
observation: x0 predictions tend to be highly correlated across neighboring
denoising steps, so we can detect when the trajectory has stabilized and
reuse the cached x0_pred for the next step instead of running the 2B-param
DiT again.

Toggles:
  BENCHMARK_DIT_CACHE=1           Enable DiT output caching across denoising steps.
  BENCHMARK_DIT_CACHE_THRESHOLD   Cosine-similarity threshold for cache hit (default 0.97).
  BENCHMARK_DIT_CACHE_WARMUP      Minimum #steps to always compute before caching (default 2).
  BENCHMARK_DIT_CACHE_MAX_SKIP    Max consecutive steps to skip before forcing recompute (default 2).
  BENCHMARK_DIT_CACHE_VERBOSE=1   Print per-step cache decisions.

With the toggle off this file is a no-op import.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch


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

        self._prev1: Optional[torch.Tensor] = None  # most-recent COMPUTED x0
        self._prev2: Optional[torch.Tensor] = None  # x0 from the step BEFORE the most-recent computed
        self._step_idx = 0
        self._skips_in_a_row = 0

        self.calls = 0
        self.dit_runs = 0
        self.dit_skips = 0

    def _cosine_sim(self, a: torch.Tensor, b: torch.Tensor) -> float:
        a_f = a.flatten().to(torch.float32)
        b_f = b.flatten().to(torch.float32)
        denom = (a_f.norm() * b_f.norm()).clamp(min=1e-12)
        return float((a_f @ b_f) / denom)

    def __call__(self, noise_x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        self.calls += 1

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

        # We approximate "next velocity will be similar to current" with
        # "last two computed velocities were similar". This is the practical
        # approximation used by most cache-the-DiT papers (e.g. TeaCache);
        # otherwise we'd need to run the DiT just to compare, defeating the
        # point.
        if self._prev2 is not None and self._skips_in_a_row < self._max_skip:
            sim = self._cosine_sim(self._prev1, self._prev2)
            if sim >= self._threshold:
                self._step_idx += 1
                self._skips_in_a_row += 1
                self.dit_skips += 1
                if self._verbose:
                    print(
                        f"[dit_cache] step={self._step_idx - 1} action=skip sim={sim:.4f}",
                        flush=True,
                    )
                return self._prev1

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

    The wrapper has a `._dit_cache` attribute attached to it for end-of-run reporting.
    """
    if not _envflag("BENCHMARK_DIT_CACHE"):
        return x0_fn
    threshold = _envfloat("BENCHMARK_DIT_CACHE_THRESHOLD", 0.97)
    warmup = _envint("BENCHMARK_DIT_CACHE_WARMUP", 2)
    max_skip = _envint("BENCHMARK_DIT_CACHE_MAX_SKIP", 2)
    verbose = _envflag("BENCHMARK_DIT_CACHE_VERBOSE")
    cache = DitCache(x0_fn, threshold, warmup, max_skip, verbose=verbose)

    def _wrapped(noise_x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return cache(noise_x, sigma)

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
