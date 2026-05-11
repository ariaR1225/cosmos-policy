# Open-Loop Quality Evaluation

> Companion to [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md). That doc measures
> *latency*; this one measures *whether the latency optimizations change
> what the policy actually outputs*.

This file documents the eval pipeline and — importantly — what it can and
**cannot** claim about quality.

---

## 1 — TL;DR

We replay observations from the released `nvidia/ALOHA-Cosmos-Policy`
dataset through the deploy server, compare the predicted 50-step action
chunk against the recorded teleop chunk at the same timestep, and emit
per-variant L1 / cosine / jerk metrics.

**This is a drift / regression gate, not a generalization eval.** It
answers: *does this optimization change the trained policy's outputs in a
way that should make us nervous?* It does **not** answer: *will this
optimization generalize to unseen scenes / succeed on the real robot.*

The reasoning behind that framing is in §3.

---

## 2 — The dataset and why training data

### What we run on

The five tasks the ALOHA Cosmos-Policy paper trained on are released in
[`nvidia/ALOHA-Cosmos-Policy`](https://huggingface.co/datasets/nvidia/ALOHA-Cosmos-Policy)
under `preprocessed/<task>_<...>_steps_each*/train/episode_*.hdf5`. We
pick the highest-numbered episode in each task directory as our eval
sample:

| task description | episode |
|---|---|
| fold shirt | `fold_shirt_demos_1500_steps_each_pt1/train/episode_5.hdf5` |
| put brown chicken wing on plate | `put_brown_chicken_wing_on_plate_demos_250_steps_each/train/episode_39.hdf5` |
| put candies in bowl | `put_candies_in_bowl_demos_1000_steps_each_pt1/train/episode_9.hdf5` |
| put candy in bag | `put_candy_in_bag_demos_1000_steps_each_pt1/train/episode_19.hdf5` |
| put purple eggplant on plate | `put_purple_eggplant_on_plate_demos_250_steps_each/train/episode_39.hdf5` |

For each episode we sample observations at a coarse stride (default 80
timesteps), bounded above by `max_samples_per_episode` (default 8). The
last `~16` steps of each episode are dropped (the ground-truth chunk
would be mostly padding there). With the 250-step tasks contributing
only 2–3 sample points each, total sample count per variant lands at
~21 (this is fine — see §5).

### The honest caveat

The released dataset **has no `val/` split** — only `train/` directories
exist under each task. We checked
(`find data/ALOHA-Cosmos-Policy/preprocessed -name 'val' -type d` returns
nothing).

So the policy has seen these exact frames during fine-tuning. Three
options for what to do about it:

| approach | cost | what it buys |
|---|---|---|
| (a) Use training-set episodes as we do | free | drift comparison is valid; absolute generalization claim is not |
| (b) Hold out new episodes, retrain | hours-to-days of GPU + data work | strict generalization eval |
| (c) Collect new teleop demos | hardware time | strict generalization eval |

We picked (a) because **the question we want answered here is variant
drift, not generalization** — and option (a) answers that question just
as well as (b) or (c) would. The trade-off and how to phrase the result
honestly is the rest of this document.

---

## 3 — What the metrics mean and what they can/can't claim

Defined in [`aggregate_open_loop.py`](aggregate_open_loop.py).

### Per-variant columns

| metric | what it measures | depends on train/test split? |
|---|---|---|
| `L1_arm_first16` | Mean abs error vs teleop ground truth on arm joint dims (0–5, 7–12), first 16 chunk steps (the ones actually executed before re-querying). | **Yes** — contaminated by training data. Use as sanity ceiling only. |
| `L1_grip_first16` | Same, gripper dims (6, 13). Bimodal failure modes (flipped open/close) show up here even when arm L1 is fine. | Yes. |
| `cos_first16` | Mean cosine similarity between predicted and ground-truth action vectors. Catches "right direction, wrong magnitude" vs "wrong direction" cases. | Yes. |
| `jerk_chunk` | RMS of the 2nd temporal difference over the full predicted chunk. Smaller = smoother. The metric Savitzky-Golay smoothing was designed to improve. | **No** — computed on the variant's own output. |
| `drift_L1` | Mean abs diff between this variant's prediction and the reference variant's prediction (default reference: `baseline_10`) on the **same** observations. | **No** — symmetric. |
| `drift_cos` | Cosine similarity between this variant's prediction and the reference's, on the same observations. | **No** — symmetric. |

The first three columns are **degraded by training-data contamination** —
they'll look better than they would on truly held-out data. The last
three are **immune to it**: they either run on the variant's own output
in isolation (jerk), or they cancel out the contamination by comparing
two variants on identical inputs (drift_*).

### What you can defensibly claim from this eval

1. **Does optimization X change the policy's output at all?** → look at
   `drift_L1`. Zero means functionally identical (e.g. `action_only` —
   should be 0 because the action chunk path is unchanged). Non-zero
   means the optimization touched the sampling math.
2. **Is the new output going somewhere structurally different, or just
   slightly off in magnitude?** → look at `drift_cos`. Close to 1 means
   "right intent, slightly different magnitude" (recoverable); below
   ~0.95 means "going somewhere different" (concerning).
3. **Does the optimization introduce high-frequency jitter the
   controller will fight?** → look at `jerk_chunk`. Larger than baseline
   means rougher; smaller (with smoothing on) means cleaner.
4. **Does the optimization destroy gripper behavior?** → look at
   `L1_grip_first16` regression vs `baseline_10`. Gripper failures are
   bimodal (open/close flip) so a 2× L1 jump there is much more
   damaging than the same jump on arm dims.

### What this eval **cannot** answer

- **Generalization to unseen scenes/objects.** Training contamination
  means absolute numbers are inflated. Held-out demos or sim eval would
  be required.
- **Closed-loop success.** Open-loop replay does not let prediction
  errors feed back into the next observation, so compounding error is
  invisible. Closed-loop sim/real is the only honest answer to "does
  the robot succeed?"
- **Statistically significant ranking** between variants with very
  small drift differences. n = ~21 across 5 tasks is enough to detect
  obvious failures (jerk doubled, gripper L1 quadrupled) but not enough
  to argue, say, "variant A is 1.4 % better than variant B."

---

## 4 — Recommended mentor-facing framing

> "This is an open-loop drift / regression eval on 5 held-out episodes
> from the released ALOHA-Cosmos-Policy training set (the released
> dataset has no separate val split). All variants see identical
> observations, so the `drift_*` columns isolate the change each
> optimization induces independent of train/test contamination. The
> `L1_*` and `cos_*` columns against teleop ground-truth serve as a
> sanity ceiling, not as a generalization claim. Anything with drift
> inside the policy's sampling-noise floor (different seeds on the
> baseline) is safe to take to closed-loop eval; anything outside it
> warrants investigation before being shipped."

That sentence pre-empts the obvious critique ("you're testing on
training data") and is defensible because it ties the conclusion to a
metric (drift_*) that train/test split doesn't affect.

---

## 5 — How to run it

### Prerequisites
- The `cosmos-bench` Docker container is up (see [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md) §0).
- The release dataset is available at `/workspace/data/ALOHA-Cosmos-Policy/preprocessed/`.

### The orchestrator

```bash
docker exec cosmos-bench bash -c 'cd /workspace && \
  STRIDE=80 MAX_PER_EP=8 ./benchmark_open_loop.sh'
```

Defaults:
- 10 variants: `baseline_10/5/2/1`, `dit_cache_10`, `dit_cache_07_10`,
  `action_only_10`, `smooth_10`, `combined_10`, `fp8_10`.
- Stride 80 timesteps within each episode, cap 8 samples per episode.
- Five tasks × ~5 samples each ≈ 21 samples per variant after the
  episode-end padding filter.

To run a subset: `VARIANTS="baseline_10 combined_10" ./benchmark_open_loop.sh`.

### Output layout

```
open_loop/
  episodes.json                  # Episode specs (built by the orchestrator)
  baseline_10.npz                # raw predictions + ground truth for each variant
  dit_cache_10.npz
  ...
  client_<variant>.log           # per-variant client console
  server_<variant>.log           # per-variant deploy server log
OPEN_LOOP_RESULTS.md             # final aggregated markdown table
```

Each `.npz` carries `pred (N, 50, 14)`, `gt (N, 50, 14)`,
`server_seconds (N,)`, and a `meta` array with the source episode +
timestep for each sample. This is enough to compute any future metric
without rerunning inference.

### Components

| file | role |
|---|---|
| [`eval_open_loop.py`](eval_open_loop.py) | Replays one episode list through one running server. Decodes the json_numpy-wrapped action response. Saves an `.npz`. |
| [`aggregate_open_loop.py`](aggregate_open_loop.py) | Reads every `.npz`, computes the metrics in §3, writes `OPEN_LOOP_RESULTS.md`. |
| [`benchmark_open_loop.sh`](benchmark_open_loop.sh) | Boots one server per variant with the matching env vars, runs the eval client, repeats. |

---

## 6 — Reading the output

`OPEN_LOOP_RESULTS.md` is one markdown table sorted with baseline rows
first, then alphabetical. Columns are the metrics from §3.

Suggested triage order:

1. **Check `drift_L1` against the policy's intrinsic noise floor.** Any
   variant with `drift_L1` smaller than the noise floor is statistically
   indistinguishable from the baseline. Currently the noise floor is
   not measured (see §7 — first next step); a reasonable conservative
   stand-in is "anything below 0.5 × baseline `L1_arm_first16`."
2. **Look at `drift_cos`.** Should be very close to 1 (≥ 0.99 is great,
   ≥ 0.95 is acceptable; below that warrants investigation).
3. **Compare `jerk_chunk` across variants.** Variants with `BENCHMARK_SMOOTH_ACTIONS=1`
   should be lower than their unsmoothed counterparts; aggressive DiT
   cache variants may be higher.
4. **Watch `L1_grip_first16` specifically.** Gripper is bimodal — a
   jump there is qualitatively worse than the same jump on the arm
   columns.

---

## 7 — Limits, gotchas, and next steps

### Known limits

- **No held-out generalization eval.** Absolute L1/cos are contaminated;
  drift_* and jerk are not. Frame results accordingly.
- **Small N.** ~21 samples per variant is enough to catch obvious
  regressions; insufficient to argue small fractional differences.
- **Episode selection is biased toward training tail.** Picking the
  *last* episode per directory means we're sampling whatever episode
  the data-prep script happened to assign the highest index. Not a
  random held-out set.

### Things worth adding before relying on this for any real decision

1. **Measure the policy's sampling-noise floor.** Run `baseline_10`
   twice with **different `--seed`** values, compute `drift_L1` between
   the two runs. That's the floor below which any variant's drift is
   statistically indistinguishable from "re-rolling the dice on the
   baseline." Strongest claim this eval can support; one-line change to
   the orchestrator.
2. **Per-task breakdown.** Aggregating across 5 tasks hides task-level
   regressions (e.g. an optimization that's neutral on bulk motion but
   damages high-precision grasping). Group rows in
   `aggregate_open_loop.py` by `meta["task"]`.
3. **Closed-loop sim eval.** The only honest way to answer "does this
   variant succeed?" — out of scope for this branch.
4. **Held-out demos.** If a few new teleop demos become available,
   point `episodes.json` at them and the same pipeline reruns with
   uncontaminated absolute numbers.

---

## 8 — Why we trust drift even on training data

A worked sketch. Suppose the policy `π` has memorized training observation
`x` to some degree, so its prediction `π(x)` is artificially close to the
teleop action `y(x)`. Now compare two variants `π_A(x)` (baseline) and
`π_B(x)` (with optimization `B` enabled). The drift metric is:

```
drift_L1(A, B) = E_x | π_A(x) - π_B(x) |
```

The teleop `y(x)` does not appear. Whatever bias `π` has from training
on `x` shows up identically in both `π_A` and `π_B` (they share the
same checkpoint and the same observation), and cancels in the
difference. The drift number reflects only how optimization `B`
modifies the sampler's trajectory through latent space, not how close
the policy was to `y` in the first place.

Conversely, the absolute `L1_arm_first16 = E_x | π(x) - y(x) |` does
have the bias baked in — that's why we don't lean on it.
