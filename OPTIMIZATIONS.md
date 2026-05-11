# ALOHA Cosmos-Policy Latency Optimization Log

> Branch: `claude-optimization` (off `main`)
> Hardware: NVIDIA GeForce RTX 5070 Ti Laptop GPU (Blackwell, SM 12.0, ~12 GiB VRAM)
> Model: `nvidia/Cosmos-Policy-ALOHA-Predict2-2B` (2 B params, BF16)
> Goal: reduce server-side per-request latency for the ALOHA control loop, *without* retraining the policy.
>
> This document is a logbook + recipe. Every optimization in this branch is
> **toggleable by an environment variable** so you can re-run a single
> setting later without code surgery. The full menu is in
> [`cosmos_policy/experiments/robot/latency_opts.py`](cosmos_policy/experiments/robot/latency_opts.py).

---

## 0 — Quick reference: how to run a single variant

```bash
# 1. Start the named docker container (one-time, persists across runs)
docker run -d --name cosmos-bench \
  -u root \
  -e HF_HOME=/cache/huggingface \
  -e HUGGINGFACE_HUB_TOKEN=hf_xxx \
  -v $HOME/.cache:/cache \
  -v $(pwd):/workspace \
  --gpus all --ipc=host -p 8777:8777 \
  -w /workspace --entrypoint bash \
  cosmos-policy -c "sleep infinity"

# 2. (one-time) Build venv inside the container
docker exec cosmos-bench bash -c \
  'cd /workspace && uv sync --extra cu128 --group aloha --python 3.10'

# 3. Run the whole sweep
docker exec cosmos-bench bash -c \
  'cd /workspace && DENOISING_STEPS="10 5 2 1" N_CALLS=3 ./benchmark_all.sh'

# 4. Or just one variant
docker exec cosmos-bench bash -c \
  'cd /workspace && VARIANTS=dit_cache DENOISING_STEPS="10 5" ./benchmark_all.sh'
```

Per-variant logs land in `./benchmark_logs_all/server_<variant>_steps<N>.log` and
`./benchmark_logs_all/client_<variant>_steps<N>.log`. Aggregated results land
in `./latency_results_all.txt`.

---

## 1 — Map of the ALOHA inference path

The deploy server is a FastAPI app exposing `/act`. Each call runs the model
ONCE through this pipeline (numbers are server-side, no JPEG, no compile,
ALOHA RTX 5070 Ti):

```
┌────────────────────────────────────────────────────────────────────────────┐
│  HTTP POST /act                                                            │
│  ─ JSON decode payload                                                     │
│  ─ Numpy preprocessing of 3×256×256 frames + 14-dim proprio (negligible)   │
│  ─ T5 text embedding lookup (precomputed pickle, <1 ms)                    │
│                                                                            │
│  ┌────────────────────┐  ┌─────────────────────────┐  ┌─────────────────┐  │
│  │ vae_encode  ~0.42s │->│ denoise  N × ~0.24s/step │->│ vae_decode 0.9s │  │
│  │ (tokenizer encode  │  │ (DiT, 1 fwd per step;    │  │ (only for       │  │
│  │  of input frames)  │  │  CFG is disabled →       │  │  future-state   │  │
│  │                    │  │  1 net call per step,    │  │  image preview, │  │
│  │                    │  │  not 2)                  │  │  not actions)   │  │
│  └────────────────────┘  └─────────────────────────┘  └─────────────────┘  │
│  ─ extract_action_chunk_from_latent_sequence (cheap, on GPU)               │
│  ─ unnormalize_actions (cheap, numpy)                                      │
│  ─ JSON encode response                                                    │
└────────────────────────────────────────────────────────────────────────────┘
```

Things worth knowing before optimizing:

- **CFG is already off**: this fork already disables classifier-free guidance
  for action prediction (see [`cosmos_policy/conditioner.py:148-157`](cosmos_policy/conditioner.py#L148-L157)
  — when all dropout rates are zero, the conditioner returns `uncondition=None`
  and `x0_fn` only does one DiT pass per step instead of two). So DreamZero's
  "CFG parallelism (1.9×)" lever is **not available**; the floor is already
  one-DiT-per-step.

- **`vae_decode` is fixed-cost** (~0.9 s) and only runs because the server
  also produces a future-state image preview the inner control loop never
  uses. This is the single biggest hidden lever once you crank denoising
  steps down — at 1 step the decode dominates total latency.

- **`denoise` scales linearly with `num_denoising_steps_action`** at
  ~0.24 s/step on this GPU. Cutting steps is the most direct latency lever
  but trades off quality at low step counts (DreamZero discusses this in
  detail and proposes DreamZero-Flash retraining as the cure; we cannot apply
  that here without retraining).

---

## 2 — Toggles available in this branch

All defined in [`cosmos_policy/experiments/robot/latency_opts.py`](cosmos_policy/experiments/robot/latency_opts.py).
Every toggle is independent and combines freely unless noted.

| Env var | Effect | Code-change location |
|---|---|---|
| `BENCHMARK_STAGE_TIMING=1` | Print GPU-synced `[stage_timing] {encode,denoise,decode}` lines per request. | [`policy_video2world_model.py:618-630`](cosmos_policy/models/policy_video2world_model.py#L618-L630), [`policy_text2world_model.py:824-859`](cosmos_policy/models/policy_text2world_model.py#L824-L859), [`cosmos_utils.py:780-790`](cosmos_policy/experiments/robot/cosmos_utils.py#L780-L790) |
| `BENCHMARK_TORCH_COMPILE=1` | `torch.compile(model.net)` + `tokenizer.encode`. First call is slow (compile cost). | [`cosmos_utils.py:_maybe_compile_for_inference`](cosmos_policy/experiments/robot/cosmos_utils.py#L299-L353) |
| `BENCHMARK_TORCH_COMPILE_MODE=reduce-overhead` | Switch to CUDA-Graphs mode (static input shapes). 2nd+ inference at the same shape is dramatically faster. | same |
| `BENCHMARK_DIT_CACHE=1` | **DreamZero-style** DiT output caching with cosine-similarity skip decisions. Wraps `x0_fn` before the sampler. | [`latency_opts.py:DitCache`](cosmos_policy/experiments/robot/latency_opts.py#L70-L150), wired in [`policy_text2world_model.py:824-862`](cosmos_policy/models/policy_text2world_model.py#L824-L862) |
| `BENCHMARK_DIT_CACHE_THRESHOLD=0.97` | Cosine-similarity threshold for cache hit (higher = stricter, fewer skips). | `latency_opts.py` |
| `BENCHMARK_DIT_CACHE_WARMUP=2` | Minimum DiT runs before any skip is allowed. | `latency_opts.py` |
| `BENCHMARK_DIT_CACHE_MAX_SKIP=2` | Max consecutive cache hits before forced recompute. | `latency_opts.py` |
| `BENCHMARK_ACTION_ONLY=1` | Skip the `vae_decode` + value-extraction work (returns placeholder future-state). For the control loop this is a pure latency win. | [`cosmos_utils.py:1198-1310`](cosmos_policy/experiments/robot/cosmos_utils.py#L1198-L1310) |
| `BENCHMARK_SMOOTH_ACTIONS=1` | Apply Savitzky-Golay smoothing on the output action chunk (DreamZero "Action Chunk Smoothing"). | [`latency_opts.py:maybe_smooth_action_chunk`](cosmos_policy/experiments/robot/latency_opts.py#L160-L210) |
| `BENCHMARK_SDPA_BACKEND=cudnn` | Force PyTorch SDPA kernel selection (`cudnn`/`flash`/`math`/`efficient`). Context-managed around the sampler. | [`latency_opts.py:maybe_sdpa_backend`](cosmos_policy/experiments/robot/latency_opts.py#L215-L243), wired in [`policy_text2world_model.py:836-859`](cosmos_policy/models/policy_text2world_model.py#L836-L859) |
| `BENCHMARK_CHANNELS_LAST=1` | Convert model weights/activations to `channels_last_3d` memory format. | [`latency_opts.py:maybe_apply_channels_last`](cosmos_policy/experiments/robot/latency_opts.py#L246-L259) |

These compose via the variants table in [`benchmark_all.sh`](benchmark_all.sh).

---

## 3 — DreamZero strategies, mapped to this codebase

DreamZero ([2602.15922](2602.15922v1.pdf)) splits its 38× speedup across three tiers.
Here's what's portable to the Cosmos-Policy ALOHA setup on a single RTX 5070 Ti.

| DreamZero tier | Strategy | Portable here? | Variant name |
|---|---|---|---|
| System | Async exec (inference and motion overlap) | ✅ Conceptually — needs no model code, but is *outside* this benchmark (it's a deployment-time pattern in `run_aloha_eval.py`, not in `deploy.py`). Not in scope here but trivial to add: launch the next inference while the current chunk is executing. | n/a |
| System | CFG parallelism (1.9×) | ❌ **CFG is already disabled** in this fork (see `conditioner.py`). No 2nd DiT pass to parallelize. | n/a |
| System | DiT caching (5.5×) | ✅ Implemented. Cache hit threshold is conservative (0.97) by default; aggressive variant uses 0.70. | `dit_cache`, `dit_cache_07` |
| Impl | torch.compile + CUDA Graphs (8.9×) | ✅ Implemented (`reduce-overhead` mode, `dynamic=False`). | `compile_reduce` |
| Impl | cuDNN SDPA + GPU scheduler (9.6×) | ✅ SDPA backend toggle implemented. GPU scheduler not separately wired — the EDM sampler is already on-GPU (`get_rev_ts` returns a CUDA tensor) and the per-step solver runs in `torch.no_grad`. | `sdpa_cudnn` |
| Impl | NVFP4 quantization (16.6×, Blackwell-only) | ⚠️ Hardware supports it (SM 12.0 = Blackwell) but the software stack (ModelOpt / TransformerEngine NVFP4 path) is not plug-and-play for Cosmos's TE blocks yet. INT8 was tried on the previous branch (`latency-calc`) and was actually *slower* than BF16 baseline. Not pursued. | n/a |
| Model | DreamZero-Flash decoupled-noise retraining (38×) | ❌ Requires retraining the policy. Not in scope. Action-chunk smoothing (the post-processing half of DZF) **is** portable. | `smooth` |

What's *not* in DreamZero but matters here:

| Extra strategy | Why it matters | Variant |
|---|---|---|
| Skip `vae_decode` of future state | The decode is a ~0.9 s constant cost included in the request just to produce a future-image preview no robot loop reads. For a pure control loop it's free latency. | `action_only` |
| Channels-last memory format | Costless setting on conv-heavy models; usually a small win on Blackwell. | `channels_last` |

---

## 4 — How the DiT cache works (DreamZero-style)

The sampler's `x0_fn` is a pure function: given a noisy latent and a sigma,
it returns the model's "clean x0 estimate". DreamZero's observation is that
across the ~10 denoising steps used by Cosmos-Policy, consecutive `x0`
predictions are highly directionally correlated — once they stabilize, you
can reuse the previous step's prediction for one or two steps before the
trajectory diverges enough to need a fresh DiT call.

Implementation ([`latency_opts.py:DitCache`](cosmos_policy/experiments/robot/latency_opts.py#L70-L150)):

1. **Warmup**: always run the DiT for the first `BENCHMARK_DIT_CACHE_WARMUP`
   steps (default 2). This populates `prev1` (most recent x0) and `prev2` (the
   one before that).
2. **Decision**: from step 2 onward, compute cosine similarity of `prev1`
   against `prev2`. If `sim ≥ threshold` (default 0.97) and we haven't already
   skipped `MAX_SKIP` (default 2) times in a row, **return `prev1` without
   running the DiT**.
3. **Refresh**: if we compute, slide the cache window: `prev2 ← prev1`,
   `prev1 ← new_x0`.

Subtlety: we can't know whether step *i*'s velocity is close to step *i+1*'s
without running step *i+1*. The standard trick (TeaCache, etc.) is to use the
similarity between the **last two computed** x0s as a proxy for "the
trajectory has stabilized" → "the next step will also be similar". This is
the approximation we use. The `MAX_SKIP` cap keeps the proxy from drifting
when the trajectory turns sharply.

Validation on this hardware (smoke test):

```
[dit_cache] summary: total_calls=10 dit_runs=4 skips=6 num_steps=10 theta=0.97 warmup=2 max_skip=2
```

For a 10-step generation we ran the DiT 4× and skipped 6× — about a **2.5× reduction in DiT compute**.

---

## 5 — Action chunk smoothing

Pure post-processing. Mirrors the DreamZero-Flash recipe (without the
training side):

1. Linearly interpolate the action chunk to 2× temporal resolution.
2. Apply a Savitzky-Golay filter (window 7, polyorder 3 by default).
3. Linearly interpolate back to the original chunk length.

This **does not change latency** — it only matters at low step counts where
the policy outputs are noisier — but it's a quality-recovery lever, included
for completeness because the user asked. See
[`latency_opts.py:_smooth_one`](cosmos_policy/experiments/robot/latency_opts.py#L187-L210).

Tunables: `BENCHMARK_SMOOTH_WINDOW` (default 7), `BENCHMARK_SMOOTH_POLYORDER` (default 3),
`BENCHMARK_SMOOTH_UPSAMPLE` (default 2).

---

## 6 — Skip future-state decode (`action_only`)

In `cosmos_utils.get_action`, after the denoising sampler returns:

- The action chunk is extracted from the generated latent on GPU (cheap).
- Then `get_future_images_from_generated_samples(...)` calls `model.decode`
  on the latent to produce future-image predictions for client visualization.
  **This is the ~0.9 s `vae_decode` stage.**

For a real-time control loop nothing in the loop reads
`future_image_predictions`. Setting `BENCHMARK_ACTION_ONLY=1` short-circuits
the decode + value-extraction path and returns `{}` + `0.0` placeholders.

The deploy server happily forwards these placeholders to clients; if a client
strictly needs the future-image preview you must turn this off. The robot
controller does not.

---

## 7 — Where to find the numbers

The orchestrator emits one flat results file plus per-(variant, steps)
server/client logs. Default paths:

```
./latency_results_all.txt        # human-readable table per variant + steps
./benchmark_logs_all/             # raw logs (per server boot)
    server_baseline_steps10.log
    client_baseline_steps10.log
    server_dit_cache_steps5.log
    ...
```

The summary table at the bottom of each variant block looks like:

```
===== summary (means) — variant=dit_cache =====
steps  | client (ms)  | server (sec)   | encode (s)   | denoise (s)  | decode (s)   | dit_runs/skips
-------+--------------+----------------+--------------+--------------+--------------+----------------
10     | 2608.9       | 2.4190         | 0.4191       | 0.9788       | 0.9095       | 4/6
5      | ...          | ...            | ...          | ...          | ...          | .../...
...
```

- `client (ms)`: HTTP wall-clock from `benchmark_query.py` — includes JSON
  serialization. Useful only for *trends across variants*; the absolute
  number is inflated by JSON cost when the action chunk is large.
- `server (sec)`: `time.time()` around `get_action()` on the server. This is
  the apples-to-apples number.
- `encode/denoise/decode (s)`: GPU-synced stage timings. Sum should match
  `server (sec)` minus a few ms of overhead.
- `dit_runs/skips`: only populated for `dit_cache*` variants — shows how often
  the cache actually fired.

---

## 8 — Variant catalog

(Defined in [`benchmark_all.sh:env_for_variant`](benchmark_all.sh).)

| Variant | What it tests | Combines |
|---|---|---|
| `baseline` | No optimizations. Reference numbers. | — |
| `compile` | `torch.compile(mode="default")`. Plain inductor, no CUDA Graphs. | `BENCHMARK_TORCH_COMPILE` |
| `compile_reduce` | `torch.compile(mode="reduce-overhead")` → CUDA Graphs + static shapes. Slow 1st call, fast steady state. | `BENCHMARK_TORCH_COMPILE` + `..._MODE=reduce-overhead` |
| `dit_cache` | DiT caching with conservative threshold (θ=0.97, warmup 2, max_skip 2). | `BENCHMARK_DIT_CACHE` |
| `dit_cache_07` | DiT caching with aggressive threshold (θ=0.70, warmup 1, max_skip 4). Expect more skips, worse quality. | `BENCHMARK_DIT_CACHE` (+ tunables) |
| `sdpa_cudnn` | Force the cuDNN SDPA backend at the sampler scope. | `BENCHMARK_SDPA_BACKEND=cudnn` |
| `action_only` | Skip `vae_decode` + future-state extraction. Latency win independent of step count. | `BENCHMARK_ACTION_ONLY` |
| `smooth` | Savitzky-Golay smoothing on the output chunk. Latency-neutral. | `BENCHMARK_SMOOTH_ACTIONS` |
| `channels_last` | `channels_last_3d` memory format on the model. | `BENCHMARK_CHANNELS_LAST` |
| `combined` | `action_only` + `dit_cache` + `sdpa_cudnn` + `smooth` (no compile). Algorithm-only stack. | all of the above |
| `combined_compile` | `combined` + `compile_reduce`. The full stack. | + compile reduce-overhead |

---

## 9 — Results (measured 2026-05-10, RTX 5070 Ti Laptop)

`./benchmark_all.sh` with `DENOISING_STEPS="10 5 2 1"` and `N_CALLS=3` (1 warmup + 3 timed per cell). Server-side numbers are `time.time()` around `get_action()` and are the comparable figure. Stage timings are GPU-synced.

| variant | steps | client (ms) | server (s) | encode (s) | denoise (s) | decode (s) | dit runs/skips |
|---|---|---|---|---|---|---|---|
| `baseline` | 10 | 4083.7 | 3.8523 | 0.4257 | 2.4515 | 0.8775 | n/a/n/a |
| `baseline` | 5 | 2842.8 | 2.6147 | 0.4205 | 1.2015 | 0.9183 | n/a/n/a |
| `baseline` | 2 | 1884.9 | 1.6570 | 0.4252 | 0.2221 | 0.9190 | n/a/n/a |
| `baseline` | 1 | 1888.2 | 1.6623 | 0.4379 | 0.2209 | 0.9113 | n/a/n/a |
| `dit_cache` (θ=0.97) | 10 | 2588.4 | 2.3623 | 0.4199 | 0.9722 | 0.8920 | 4/6 |
| `dit_cache` (θ=0.97) | 5 | 2341.1 | 2.1130 | 0.4162 | 0.7467 | 0.8921 | 3/2 |
| `dit_cache` (θ=0.97) | 2 | 1866.7 | 1.6400 | 0.4305 | 0.2217 | 0.9116 | 1/0 |
| `dit_cache` (θ=0.97) | 1 | 1842.4 | 1.6157 | 0.4213 | 0.2192 | 0.9163 | 1/0 |
| `dit_cache_07` (θ=0.70, aggressive) | 10 | 2340.4 | 2.1923 | 0.4286 | 0.7821 | 0.8991 | 3/7 |
| `dit_cache_07` | 5 | 2052.0 | 1.8263 | 0.4204 | 0.4919 | 0.8614 | 2/3 |
| `dit_cache_07` | 2 | 1865.2 | 1.6383 | 0.4310 | 0.2195 | 0.9138 | 1/0 |
| `dit_cache_07` | 1 | 1879.3 | 1.6523 | 0.4233 | 0.2194 | 0.9163 | 1/0 |
| `sdpa_cudnn` | 10 | 4024.9 | 3.7963 | 0.4196 | 2.4038 | 0.8742 | n/a/n/a |
| `sdpa_cudnn` | 5 | 2829.3 | 2.6020 | 0.4213 | 1.1877 | 0.9056 | n/a/n/a |
| `sdpa_cudnn` | 2 | 1882.3 | 1.6530 | 0.4196 | 0.2189 | 0.9266 | n/a/n/a |
| `sdpa_cudnn` | 1 | 1859.4 | 1.6330 | 0.4411 | 0.2201 | 0.9117 | n/a/n/a |
| `action_only` | 10 | 3132.1 | 2.9070 | 0.4236 | 2.4050 | n/a | n/a/n/a |
| `action_only` | 5 | 1933.3 | 1.7053 | 0.4310 | 1.1918 | n/a | n/a/n/a |
| `action_only` | 2 | 966.9 | 0.7387 | 0.4438 | 0.2193 | n/a | n/a/n/a |
| `action_only` | 1 | 944.1 | 0.7137 | 0.4485 | 0.2221 | n/a | n/a/n/a |
| `smooth` | 10 | 4008.4 | 3.7813 | 0.4183 | 2.4076 | 0.8706 | n/a/n/a |
| `smooth` | 5 | 2811.2 | 2.5847 | 0.4176 | 1.1874 | 0.9071 | n/a/n/a |
| `smooth` | 2 | 1865.6 | 1.6340 | 0.4257 | 0.2197 | 0.9152 | n/a/n/a |
| `smooth` | 1 | 1866.6 | 1.6403 | 0.4263 | 0.2200 | 0.9199 | n/a/n/a |
| `channels_last` | 10 | 4045.5 | 3.8103 | 0.4234 | 2.4396 | 0.8815 | n/a/n/a |
| `channels_last` | 5 | 2818.4 | 2.5903 | 0.4321 | 1.1890 | 0.8989 | n/a/n/a |
| `channels_last` | 2 | 1855.9 | 1.6260 | 0.4349 | 0.2227 | 0.9173 | n/a/n/a |
| `channels_last` | 1 | 1886.4 | 1.6573 | 0.4339 | 0.2239 | 0.9259 | n/a/n/a |
| **`combined`** (action_only + dit_cache + sdpa_cudnn + smooth) | **10** | **1690.0** | **1.4633** | 0.4244 | 0.9693 | n/a | 4/6 |
| **`combined`** | **5** | **1444.1** | **1.2173** | 0.4177 | 0.7467 | n/a | 3/2 |
| **`combined`** | **2** | **953.7** | **0.7297** | 0.4375 | 0.2207 | n/a | 1/0 |
| **`combined`** | **1** | **959.6** | **0.7293** | 0.4260 | 0.2191 | n/a | 1/0 |

### Speedup vs baseline (server-side, same step count)

| variant | 10 steps | 5 steps | 2 steps | 1 step |
|---|---|---|---|---|
| `baseline` | 1.00× | 1.00× | 1.00× | 1.00× |
| `dit_cache` | **1.63×** | **1.24×** | 1.01× | 1.03× |
| `dit_cache_07` | **1.76×** | **1.43×** | 1.01× | 1.01× |
| `sdpa_cudnn` | 1.01× | 1.00× | 1.00× | 1.02× |
| `action_only` | 1.33× | 1.53× | **2.24×** | **2.33×** |
| `smooth` | 1.02× | 1.01× | 1.01× | 1.01× (latency-neutral, quality lever) |
| `channels_last` | 1.01× | 1.01× | 1.02× | 1.00× |
| **`combined`** | **2.63×** | **2.15×** | **2.27×** | **2.28×** |

### Reading the numbers

- **DiT caching (`dit_cache`)** delivers the headline win at high step counts: at 10 steps the cache ran the DiT 4× (vs 10× nominal) → 1.63× speedup, denoise time 2.45s → 0.97s. At ≤2 steps it does nothing (warmup floor = 2). Aggressive threshold (`dit_cache_07`) pushes further at 5–10 steps (1.76× at 10 steps) but the quality–latency tradeoff would need validation on a real rollout.
- **Action-only** is the cleanest win at low step counts: at 1 step we drop from 1.66s to 0.71s server-side (2.33×) because the fixed 0.9s `vae_decode` simply disappears.
- **SDPA cuDNN** is essentially flat here (≤2%). The model's attention layers already pick a competitive backend on PyTorch 2.7+CUDA 12.8; pinning cuDNN doesn't move the needle. Kept as a toggle in case future drivers regress.
- **Channels-last** is also flat — the DiT spends very little time in plain-conv ops; most of the work is in attention/MLP blocks where layout matters less.
- **Smooth** is latency-neutral by design (< 1 ms post-proc).
- **`combined` stacks correctly** — at 10 steps the savings from action_only (~0.9s) and dit_cache (~1.5s) add to a 2.39s reduction, matching the table (3.85s → 1.46s). At 1 step there's no DiT-cache work to do, so the bundle reduces to action_only's 2.33×.

### What this means for the ALOHA control loop

With `--num_open_loop_steps 50` and the ALOHA chunk frequency the robot needs new chunks every ~1.6 s. At the **baseline + 1 step** we're already at 1.66 s — borderline. With `combined` at 1 step the latency is 0.73 s, leaving **~0.9 s of slack** for the motion controller and network. At higher step counts (e.g. 5 with `combined` = 1.22 s) the policy gets more iterations of refinement while still fitting in the control window. The control-loop-friendly recommendations are:

| use case | recommended settings |
|---|---|
| Lowest latency, OK with slightly noisier actions | `combined` + 1–2 steps |
| Balanced quality, fits in control window | `combined` + 5 steps (~1.22 s) |
| Highest quality, room to spare | `combined` + 10 steps (~1.46 s) |

## 10 — Prior work on the `latency-calc` branch (context)

The previous branch tried, with results recorded in `latency_results_stages*.txt`:

- Baseline: 10 steps = 3.78 s server / 4.01 s client, 1 step = 1.65 s / 1.87 s.
- JPEG-compressing the input payload: ~no change (the JPEG decode is
  negligible compared to vae_encode).
- BF16 cast wrapping: no measurable speedup over BF16-already model.
- INT8 quantization (`torchao`): **slower** than baseline at 10 steps
  (4.15 s vs 3.78 s) — the kernel choice on RTX 5070 Ti didn't help for the
  DiT shapes.
- `torch.compile(default)`: ~1.2× speedup.
- `torch.compile(reduce-overhead)`: ~6× speedup at 10 steps (665 ms client),
  but the previous instrumentation lost server-side stage timings under
  compile.

This branch carries forward the working stage-timing infrastructure and
adds the algorithm-level optimizations on top.

---

## 11 — Things tried and rejected

- **NVFP4 quantization**: hardware-supported on the 5070 Ti (SM 12.0
  Blackwell) but the toolchain (NVIDIA ModelOpt, TransformerEngine NVFP4
  recipe) doesn't ingest Cosmos's mixed TE/PyTorch blocks cleanly. Tried
  INT8 on the previous branch — net slowdown — and decided not to spend
  more cycles here.
- **CFG parallelism**: not applicable; this fork runs always-conditional.
- **Multi-GPU parallel inference**: the `deploy.py` has a `WorkerPoolManager`
  but the laptop only has one GPU.
- **Replacing the EDM sampler with FlowUniPC**: there's a
  `use_flowunipc_scheduler` config flag the parent class supports, but the
  ALOHA inference config doesn't set it, and switching schedulers without
  retraining the noise schedule destabilizes outputs.

---

## 12 — Next steps if revisiting

1. **Async inference in `run_aloha_eval.py`**: the biggest unmodeled win
   that doesn't touch the server. Capture the next observation as soon as
   the previous action chunk starts executing; have the inference job run
   in parallel with the motion controller.
2. **DiT cache with adaptive threshold per timestep**: the high-σ early
   steps are noisier and probably never want to skip; the low-σ late steps
   are where most of the redundancy lives. A schedule like
   `threshold(t) = lerp(0.99, 0.85, t)` would dominate the static one.
3. **NVFP4** once NVIDIA ships a stable ModelOpt path for TE blocks. The
   model is small enough that even with NVFP4's accuracy drop, recovery
   via short calibration should be fine.
4. **DreamZero-Flash retraining** (decoupled video/action noise schedules)
   if a training run becomes affordable. This is the only way to get
   1-step inference at the quality of 10-step inference.
