"""DiT velocity cache for ALOHA Cosmos-Policy inference.

Inspired by DreamZero (Tier-3 system optimization, "DiT caching"). The
observation: x0 predictions tend to be highly correlated across neighboring
denoising steps, so we can detect when the trajectory has stabilized and
reuse the cached x0_pred for the next step instead of running the 2B-param
DiT again.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch


# Tuned on RTX 5070 Ti Laptop with the ALOHA Cosmos-Policy 2B checkpoint.
# theta=0.97 produces 4 DiT runs out of 10 denoising steps with no measurable
# drift vs. the no-cache baseline (see OPEN_LOOP_RESULTS.md on the
# claude-optimization branch).
DIT_CACHE_THRESHOLD = 0.97
DIT_CACHE_WARMUP = 2
DIT_CACHE_MAX_SKIP = 2


class DitCache:
    """Stateful wrapper around an x0_fn that elides redundant DiT calls.

    State is owned by the wrapper (not the caller) so the cache stays alive
    across all step_fn calls within one generate_samples_from_batch() call,
    and is reset when a new wrapper is created (one per generation).
    """

    def __init__(
        self,
        x0_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        threshold: float = DIT_CACHE_THRESHOLD,
        warmup_steps: int = DIT_CACHE_WARMUP,
        max_skip: int = DIT_CACHE_MAX_SKIP,
    ):
        self._x0_fn = x0_fn
        self._threshold = float(threshold)
        self._warmup_steps = int(warmup_steps)
        self._max_skip = int(max_skip)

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
                return self._prev1

        x0 = self._x0_fn(noise_x, sigma)
        self._prev2 = self._prev1
        self._prev1 = x0
        self._step_idx += 1
        self.dit_runs += 1
        self._skips_in_a_row = 0
        return x0


def wrap_x0_fn_with_cache(x0_fn: Callable) -> Callable:
    """Wrap x0_fn with DitCache. The wrapper has a `._dit_cache` attribute
    for end-of-run reporting via report_dit_cache().
    """
    cache = DitCache(x0_fn)

    def _wrapped(noise_x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return cache(noise_x, sigma)

    _wrapped._dit_cache = cache  # type: ignore[attr-defined]
    return _wrapped


def report_dit_cache(wrapped: Callable, num_steps: int) -> None:
    cache = getattr(wrapped, "_dit_cache", None)
    if cache is None:
        return
    print(
        f"[dit_cache] total_calls={cache.calls} dit_runs={cache.dit_runs} "
        f"skips={cache.dit_skips} num_steps={num_steps} "
        f"theta={cache._threshold} warmup={cache._warmup_steps} max_skip={cache._max_skip}",
        flush=True,
    )
