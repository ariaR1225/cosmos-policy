#!/usr/bin/env bash
# benchmark_open_loop.sh — run eval_open_loop.py against each variant.
#
# Boots one deploy server per variant, replays a small held-out demo set
# at a coarse stride, saves (predicted_chunk, ground_truth_chunk) tensors
# to /workspace/open_loop/<variant>_<N>.npz. At the end, calls
# aggregate_open_loop.py to produce OPEN_LOOP_RESULTS.md.
#
# Variants (override with VARIANTS env var):
#   baseline_10, dit_cache_10, dit_cache_07_10, action_only_10, smooth_10,
#   combined_10, fp8_10
#   plus baseline at step counts 5 / 2 / 1 for the step-count quality study.
#
# Held-out episodes are the LAST hdf5 in each task directory — the model
# trained on these but the variant comparisons are what we care about,
# not absolute generalization.

set -uo pipefail

SERVER_PORT="${SERVER_PORT:-8777}"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-900}"
PORT_FREE_TIMEOUT="${PORT_FREE_TIMEOUT:-60}"
STRIDE="${STRIDE:-100}"
MAX_PER_EP="${MAX_PER_EP:-12}"

# Each entry: <name>|<denoise_steps>|<env vars to export>
DEFAULT_VARIANTS=(
  "baseline_10|10|BENCHMARK_STAGE_TIMING=1"
  "baseline_5|5|BENCHMARK_STAGE_TIMING=1"
  "baseline_2|2|BENCHMARK_STAGE_TIMING=1"
  "baseline_1|1|BENCHMARK_STAGE_TIMING=1"
  "dit_cache_10|10|BENCHMARK_STAGE_TIMING=1 BENCHMARK_DIT_CACHE=1 BENCHMARK_DIT_CACHE_THRESHOLD=0.97 BENCHMARK_DIT_CACHE_WARMUP=2 BENCHMARK_DIT_CACHE_MAX_SKIP=2"
  "dit_cache_07_10|10|BENCHMARK_STAGE_TIMING=1 BENCHMARK_DIT_CACHE=1 BENCHMARK_DIT_CACHE_THRESHOLD=0.70 BENCHMARK_DIT_CACHE_WARMUP=1 BENCHMARK_DIT_CACHE_MAX_SKIP=4"
  "action_only_10|10|BENCHMARK_STAGE_TIMING=1 BENCHMARK_ACTION_ONLY=1"
  "smooth_10|10|BENCHMARK_STAGE_TIMING=1 BENCHMARK_SMOOTH_ACTIONS=1"
  "combined_10|10|BENCHMARK_STAGE_TIMING=1 BENCHMARK_ACTION_ONLY=1 BENCHMARK_DIT_CACHE=1 BENCHMARK_DIT_CACHE_THRESHOLD=0.97 BENCHMARK_DIT_CACHE_WARMUP=2 BENCHMARK_SDPA_BACKEND=cudnn BENCHMARK_SMOOTH_ACTIONS=1"
  "fp8_10|10|BENCHMARK_STAGE_TIMING=1 BENCHMARK_FP8=1"
)
if [[ -n "${VARIANTS-}" ]]; then
  # shellcheck disable=SC2206
  VARIANTS_ARR=( ${VARIANTS} )
  selected=()
  for w in "${VARIANTS_ARR[@]}"; do
    for spec in "${DEFAULT_VARIANTS[@]}"; do
      [[ "${spec%%|*}" == "${w}" ]] && selected+=( "${spec}" )
    done
  done
  VARIANT_SPECS=( "${selected[@]}" )
else
  VARIANT_SPECS=( "${DEFAULT_VARIANTS[@]}" )
fi

OUT_DIR="${OUT_DIR:-/workspace/open_loop}"
mkdir -p "${OUT_DIR}"

# Build episode_specs.json from held-out episodes.
EPISODES_JSON="${OUT_DIR}/episodes.json"
PY_BIN="${PY_BIN:-/workspace/.venv/bin/python}"
"${PY_BIN}" - <<'PY' "${EPISODES_JSON}"
import json, os, sys, glob
out = sys.argv[1]
DATA_ROOT = "/workspace/data/ALOHA-Cosmos-Policy/preprocessed"
TASK_MAP = {
    "fold_shirt_demos": "fold shirt",
    "put_candies_in_bowl_demos": "put candies in bowl",
    "put_candy_in_bag_demos": "put candy in bag",
    "put_purple_eggplant_on_plate_demos": "put purple eggplant on plate",
    "put_brown_chicken_wing_on_plate_demos": "put brown chicken wing on plate",
}
specs = []
# Pick LAST hdf5 in each task directory as the held-out episode for that task.
# We aggregate across multiple subdirs per task (the ALOHA dataset splits each
# task into "pt1/pt2/pt3" chunks).
seen_tasks = set()
for task_dir in sorted(os.listdir(DATA_ROOT)):
    task_path = os.path.join(DATA_ROOT, task_dir, "train")
    if not os.path.isdir(task_path):
        continue
    # Match against TASK_MAP prefixes.
    matched = None
    for prefix, name in TASK_MAP.items():
        if task_dir.startswith(prefix):
            matched = name
            break
    if matched is None or matched in seen_tasks:
        continue
    seen_tasks.add(matched)
    hdf5s = sorted(glob.glob(os.path.join(task_path, "episode_*.hdf5")),
                   key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
    if not hdf5s:
        continue
    specs.append({"hdf5": hdf5s[-1], "task_description": matched, "max_steps": 400})
print("Selected episodes:")
for s in specs:
    print(f"  {s['hdf5']}  -> '{s['task_description']}'")
with open(out, "w") as f:
    json.dump(specs, f, indent=2)
PY

if [[ ! -f "${EPISODES_JSON}" ]]; then
  echo "no episode specs were generated; aborting" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Server lifecycle helpers (copied from benchmark_all.sh — same idea)
# ---------------------------------------------------------------------------
DEPLOY_CMD=(
  uv run --extra cu128 --python 3.10
  -m cosmos_policy.experiments.robot.aloha.deploy
  --config cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80__inference_only
  --ckpt_path nvidia/Cosmos-Policy-ALOHA-Predict2-2B
  --config_file cosmos_policy/config/config.py
  --use_third_person_image True --use_wrist_image True --num_wrist_images 2
  --use_proprio True --normalize_proprio True --unnormalize_actions True
  --dataset_stats_path nvidia/Cosmos-Policy-ALOHA-Predict2-2B/aloha_dataset_statistics.json
  --t5_text_embeddings_path nvidia/Cosmos-Policy-ALOHA-Predict2-2B/aloha_t5_embeddings.pkl
  --chunk_size 50 --num_open_loop_steps 50
  --deterministic True --seed 195
  --port "${SERVER_PORT}"
)
DEPLOY_PROC_PATTERN='cosmos_policy\.experiments\.robot\.aloha\.deploy'

kill_deploy_procs() {
  pkill -TERM -f "${DEPLOY_PROC_PATTERN}" 2>/dev/null || true
  for _ in {1..10}; do
    pgrep -f "${DEPLOY_PROC_PATTERN}" >/dev/null 2>&1 || return 0
    sleep 0.5
  done
  pkill -KILL -f "${DEPLOY_PROC_PATTERN}" 2>/dev/null || true
  sleep 1
}
SERVER_PGID=""
cleanup() {
  [[ -n "${SERVER_PGID}" ]] && kill -TERM "-${SERVER_PGID}" 2>/dev/null || true
  sleep 1
  kill_deploy_procs
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

port_in_use() { ( exec 9<>"/dev/tcp/${SERVER_HOST}/${SERVER_PORT}" ) 2>/dev/null; }
wait_port_free() {
  local start=$(date +%s) elapsed
  while port_in_use; do
    elapsed=$(( $(date +%s) - start ))
    (( elapsed > PORT_FREE_TIMEOUT )) && return 1
    sleep 1
  done
}
wait_for_server() {
  local start=$(date +%s) elapsed
  while true; do
    if port_in_use && curl -fsS -o /dev/null --max-time 5 "http://${SERVER_HOST}:${SERVER_PORT}/docs" 2>/dev/null; then
      return 0
    fi
    pgrep -f "${DEPLOY_PROC_PATTERN}" >/dev/null 2>&1 || return 1
    elapsed=$(( $(date +%s) - start ))
    (( elapsed > SERVER_READY_TIMEOUT )) && return 1
    sleep 3
  done
}

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
echo "Open-loop eval starting; output dir: ${OUT_DIR}"
echo "Episode set: ${EPISODES_JSON}"
echo "Stride: ${STRIDE}, max samples per episode: ${MAX_PER_EP}"
echo "Variants: $(printf '%s ' "${VARIANT_SPECS[@]%%|*}")"
echo

for spec in "${VARIANT_SPECS[@]}"; do
  IFS='|' read -r name steps env_str <<< "${spec}"
  out_file="${OUT_DIR}/${name}.npz"
  echo "===== variant=${name} steps=${steps} ====="
  echo "  env: ${env_str}"

  wait_port_free || { echo "  ! port stuck; skipping"; continue; }

  LOG="${OUT_DIR}/server_${name}.log"
  : >"${LOG}"
  # shellcheck disable=SC2086
  setsid env ${env_str} HF_HOME=/cache/huggingface \
    HUGGINGFACE_HUB_TOKEN="${HUGGINGFACE_HUB_TOKEN:?must export HUGGINGFACE_HUB_TOKEN before running}" \
    "${DEPLOY_CMD[@]}" --num_denoising_steps_action "${steps}" \
    >"${LOG}" 2>&1 &
  SERVER_PGID=$(ps -o pgid= $! | tr -d ' ')

  if ! wait_for_server; then
    echo "  ! server failed to start (see ${LOG})"; cleanup; continue
  fi
  echo "  Server up."

  uv run --no-project --python 3.10 --with h5py --with numpy --with requests \
       --with imageio --with imageio-ffmpeg --with Pillow \
       python /workspace/eval_open_loop.py \
       --episodes "${EPISODES_JSON}" \
       --host "${SERVER_HOST}" --port "${SERVER_PORT}" \
       --variant_name "${name%_*}" --num_steps "${steps}" \
       --stride "${STRIDE}" --max_samples_per_episode "${MAX_PER_EP}" \
       --out "${out_file}" 2>&1 | tee "${OUT_DIR}/client_${name}.log"
  cleanup
done

echo "Aggregating ..."
uv run --no-project --python 3.10 --with numpy python /workspace/aggregate_open_loop.py \
       "${OUT_DIR}"/*.npz --reference baseline_10 --out /workspace/OPEN_LOOP_RESULTS.md
echo "Done. See /workspace/OPEN_LOOP_RESULTS.md"
