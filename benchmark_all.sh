#!/usr/bin/env bash
# benchmark_all.sh — orchestrate the full latency-optimization sweep.
#
# Each "variant" boots one deploy.py server with a specific combination of
# env-var optimization toggles, then runs benchmark_query.py against it for
# each denoising-step count in DENOISING_STEPS (1 warm-up + N timed calls
# per step count). Server-side stage timings are scraped from the server
# log between calls.
#
# Variants (override with VARIANTS env var):
#   baseline           - no toggles. The reference number.
#   compile            - BENCHMARK_TORCH_COMPILE (default mode, dynamic=False).
#   compile_reduce     - reduce-overhead mode (CUDA Graphs, static shapes).
#   dit_cache          - BENCHMARK_DIT_CACHE with default threshold.
#   dit_cache_07       - DiT cache with looser threshold 0.70 (aggressive).
#   sdpa_cudnn         - BENCHMARK_SDPA_BACKEND=cudnn.
#   action_only        - BENCHMARK_ACTION_ONLY (skip future-state VAE decode).
#   smooth             - BENCHMARK_SMOOTH_ACTIONS (Savitzky-Golay smoothing).
#   channels_last      - BENCHMARK_CHANNELS_LAST.
#   combined           - DiT cache + action-only + SDPA cudnn (algorithm-only
#                        bundle; torch.compile is opt-in because it's slow to
#                        warm up and not always compatible with the others).
#   combined_compile   - all of `combined` plus torch.compile (reduce-overhead).
#
# Each call writes its results table to a file: latency_results_all.txt.
# Per-call server logs land in ./benchmark_logs_all/.
#
# Examples:
#   ./benchmark_all.sh                         # run all variants
#   VARIANTS="baseline compile" ./benchmark_all.sh
#   DENOISING_STEPS="10 5 2 1" ./benchmark_all.sh
#   N_CALLS=3 ./benchmark_all.sh               # fewer timed calls per setting
#   QUICK=1 ./benchmark_all.sh                 # 1 warmup + 2 timed only

set -uo pipefail

DEFAULT_VARIANTS=(
  baseline
  compile
  compile_reduce
  dit_cache
  dit_cache_07
  sdpa_cudnn
  action_only
  smooth
  channels_last
  combined
  combined_compile
)
if [[ -n "${VARIANTS-}" ]]; then
  # shellcheck disable=SC2206
  VARIANTS=( ${VARIANTS} )
else
  VARIANTS=( "${DEFAULT_VARIANTS[@]}" )
fi

DENOISING_STEPS=( ${DENOISING_STEPS:-10 5 2 1} )
SERVER_PORT="${SERVER_PORT:-8777}"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-900}"
PORT_FREE_TIMEOUT="${PORT_FREE_TIMEOUT:-60}"
N_CALLS="${N_CALLS:-5}"
if [[ -n "${QUICK-}" ]]; then N_CALLS=2; fi

RESULTS_FILE="${RESULTS_FILE:-latency_results_all.txt}"
LOG_DIR="${LOG_DIR:-./benchmark_logs_all}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
QUERY_SCRIPT="${SCRIPT_DIR}/benchmark_query.py"
mkdir -p "${LOG_DIR}"

if [[ ! -f "${QUERY_SCRIPT}" ]]; then
  echo "Missing query script: ${QUERY_SCRIPT}" >&2
  exit 1
fi

# Common deploy command — generic ALOHA model in action-prediction mode.
# Each variant prepends extra env vars before this command.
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

CLIENT_CMD=(
  uv run --no-project --python 3.10
  --with requests --with numpy --with scipy
  python "${QUERY_SCRIPT}"
)

DEPLOY_PROC_PATTERN='cosmos_policy\.experiments\.robot\.aloha\.deploy'

# ---------------------------------------------------------------------------
# Per-variant env: each function declares an envs-array.
# Convention: variants that just add a toggle keep the array short; combos
# stack them so reading the script tells you exactly what each variant ran.
# ---------------------------------------------------------------------------
env_for_variant() {
  case "$1" in
    baseline)         echo "BENCHMARK_STAGE_TIMING=1" ;;
    compile)          echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_TORCH_COMPILE=1" ;;
    compile_reduce)   echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_TORCH_COMPILE=1 BENCHMARK_TORCH_COMPILE_MODE=reduce-overhead" ;;
    dit_cache)        echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_DIT_CACHE=1 BENCHMARK_DIT_CACHE_THRESHOLD=0.97 BENCHMARK_DIT_CACHE_WARMUP=2 BENCHMARK_DIT_CACHE_MAX_SKIP=2 BENCHMARK_DIT_CACHE_VERBOSE=1" ;;
    dit_cache_07)     echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_DIT_CACHE=1 BENCHMARK_DIT_CACHE_THRESHOLD=0.70 BENCHMARK_DIT_CACHE_WARMUP=1 BENCHMARK_DIT_CACHE_MAX_SKIP=4 BENCHMARK_DIT_CACHE_VERBOSE=1" ;;
    sdpa_cudnn)       echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_SDPA_BACKEND=cudnn" ;;
    action_only)      echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_ACTION_ONLY=1" ;;
    smooth)           echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_SMOOTH_ACTIONS=1" ;;
    channels_last)    echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_CHANNELS_LAST=1" ;;
    fp8)              echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_FP8=1" ;;
    nvfp4)            echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_NVFP4=1" ;;
    combined)         echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_ACTION_ONLY=1 BENCHMARK_DIT_CACHE=1 BENCHMARK_DIT_CACHE_THRESHOLD=0.97 BENCHMARK_DIT_CACHE_WARMUP=2 BENCHMARK_SDPA_BACKEND=cudnn BENCHMARK_SMOOTH_ACTIONS=1" ;;
    combined_compile) echo "BENCHMARK_STAGE_TIMING=1 BENCHMARK_ACTION_ONLY=1 BENCHMARK_DIT_CACHE=1 BENCHMARK_DIT_CACHE_THRESHOLD=0.97 BENCHMARK_DIT_CACHE_WARMUP=2 BENCHMARK_SDPA_BACKEND=cudnn BENCHMARK_SMOOTH_ACTIONS=1 BENCHMARK_TORCH_COMPILE=1 BENCHMARK_TORCH_COMPILE_MODE=reduce-overhead" ;;
    *)
      echo "Unknown variant: $1" >&2
      exit 2
      ;;
  esac
}

# ---------------------------------------------------------------------------
# Server lifecycle helpers
# ---------------------------------------------------------------------------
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
  if [[ -n "${SERVER_PGID}" ]] && kill -0 "-${SERVER_PGID}" 2>/dev/null; then
    kill -TERM "-${SERVER_PGID}" 2>/dev/null || true
    for _ in {1..10}; do
      kill -0 "-${SERVER_PGID}" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "-${SERVER_PGID}" 2>/dev/null || true
  fi
  SERVER_PGID=""
  kill_deploy_procs
}
on_signal() { cleanup; exit 130; }
trap cleanup EXIT
trap on_signal INT TERM

port_in_use() { ( exec 9<>"/dev/tcp/${SERVER_HOST}/${SERVER_PORT}" ) 2>/dev/null; }

wait_port_free() {
  local start=$(date +%s) elapsed
  while port_in_use; do
    elapsed=$(( $(date +%s) - start ))
    if (( elapsed > PORT_FREE_TIMEOUT )); then
      echo "  ! port ${SERVER_PORT} still in use after ${PORT_FREE_TIMEOUT}s" >&2
      return 1
    fi
    sleep 1
  done
}

wait_for_server() {
  local start=$(date +%s) elapsed
  while true; do
    if port_in_use; then
      if curl -fsS -o /dev/null --max-time 5 \
          "http://${SERVER_HOST}:${SERVER_PORT}/docs" 2>/dev/null; then
        return 0
      fi
    fi
    if ! pgrep -f "${DEPLOY_PROC_PATTERN}" >/dev/null 2>&1; then
      echo "  ! server process exited before becoming ready (see server log)" >&2
      return 1
    fi
    elapsed=$(( $(date +%s) - start ))
    if (( elapsed > SERVER_READY_TIMEOUT )); then
      echo "  ! timed out after ${SERVER_READY_TIMEOUT}s waiting for server" >&2
      return 1
    fi
    if (( elapsed > 0 && elapsed % 30 == 0 )); then
      echo "    ... still waiting for server (${elapsed}s elapsed)" >&2
    fi
    sleep 3
  done
}

stats() {
  awk '
    { v[NR]=$1; s+=$1; if(NR==1||$1<min)min=$1; if($1>max)max=$1 }
    END {
      if(NR==0){print "n/a"; exit}
      mean=s/NR; ss=0
      for(i=1;i<=NR;i++) ss+=(v[i]-mean)^2
      std=(NR>1)?sqrt(ss/(NR-1)):0
      printf "mean=%.4f  min=%.4f  max=%.4f  std=%.4f  n=%d", mean, min, max, std, NR
    }
  '
}

mean_only() {
  awk '{s+=$1} END{ if(NR>0) printf "%.4f", s/NR; else printf "n/a" }'
}

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
{
  echo "ALOHA Cosmos-Policy latency optimization sweep"
  echo "Date: $(date -Iseconds)"
  echo "Host: $(hostname)"
  echo "Variants: ${VARIANTS[*]}"
  echo "Denoising steps: ${DENOISING_STEPS[*]}"
  echo "Calls per setting: 1 warm-up + ${N_CALLS} timed"
  echo
} | tee "${RESULTS_FILE}"

if pgrep -f "${DEPLOY_PROC_PATTERN}" >/dev/null 2>&1; then
  echo "Detected leftover deploy.py process(es) from a previous run; killing them..."
  kill_deploy_procs
fi

for variant in "${VARIANTS[@]}"; do
  ENV_STR="$(env_for_variant "${variant}")"
  echo "===== variant=${variant} =====" | tee -a "${RESULTS_FILE}"
  echo "  env: ${ENV_STR}" | tee -a "${RESULTS_FILE}"

  declare -A CLIENT_MEAN
  declare -A SERVER_MEAN
  declare -A ENC_MEAN
  declare -A DENOISE_MEAN
  declare -A DECODE_MEAN
  declare -A DIT_RUNS
  declare -A DIT_SKIPS

  for steps in "${DENOISING_STEPS[@]}"; do
    echo
    echo "----- variant=${variant} num_denoising_steps_action=${steps} -----" | tee -a "${RESULTS_FILE}"

    SERVER_LOG="${LOG_DIR}/server_${variant}_steps${steps}.log"
    CLIENT_LOG="${LOG_DIR}/client_${variant}_steps${steps}.log"
    : >"${SERVER_LOG}" >"${CLIENT_LOG}"

    wait_port_free || { echo "  ! port not free; skipping" >&2; continue; }

    echo "  Starting server ..." | tee -a "${RESULTS_FILE}"
    # shellcheck disable=SC2086
    setsid env ${ENV_STR} HF_HUB_DISABLE_PROGRESS_BARS=1 \
      "${DEPLOY_CMD[@]}" --num_denoising_steps_action "${steps}" \
      >"${SERVER_LOG}" 2>&1 &
    SERVER_PGID=$(ps -o pgid= $! | tr -d ' ' 2>/dev/null || echo "")

    if ! wait_for_server; then
      echo "  ! server failed to start (see ${SERVER_LOG})" | tee -a "${RESULTS_FILE}"
      cleanup
      continue
    fi
    echo "  Server up." | tee -a "${RESULTS_FILE}"

    # Run client (1 warmup + N timed)
    N_CALLS_FOR_CLIENT="${N_CALLS}" "${CLIENT_CMD[@]}" "${steps}" "${SERVER_PORT}" \
      >"${CLIENT_LOG}" 2>&1
    cat "${CLIENT_LOG}" | tee -a "${RESULTS_FILE}"

    # Parse server-side timings: drop the first occurrence of each metric.
    SERVER_TIMES=$(grep -E "Action query time = " "${SERVER_LOG}" | awk '{print $(NF-1)}')
    ENC_TIMES=$(grep -E "\[stage_timing\] vae_encode = " "${SERVER_LOG}" | awk '{print $4}')
    DENOISE_TIMES=$(grep -E "\[stage_timing\] denoise = " "${SERVER_LOG}" | awk '{print $4}')
    DECODE_TIMES=$(grep -E "\[stage_timing\] vae_decode = " "${SERVER_LOG}" | awk '{print $4}')
    DIT_CACHE_SUMMARY=$(grep -E "\[dit_cache\] summary:" "${SERVER_LOG}" | tail -n 1)

    # Drop the warm-up (first measurement) for each metric.
    drop_first() { tail -n +2; }

    if [[ -n "${SERVER_TIMES}" ]]; then
      SERVER_MEAN[$steps]=$(echo "${SERVER_TIMES}" | drop_first | mean_only)
      echo "  server Action query (sec, warm-up dropped): $(echo "${SERVER_TIMES}" | drop_first | stats)" | tee -a "${RESULTS_FILE}"
    else
      SERVER_MEAN[$steps]="n/a"
      echo "  server Action query: <none>" | tee -a "${RESULTS_FILE}"
    fi
    if [[ -n "${ENC_TIMES}" ]]; then
      ENC_MEAN[$steps]=$(echo "${ENC_TIMES}" | drop_first | mean_only)
      echo "  vae_encode (sec, warm-up dropped): $(echo "${ENC_TIMES}" | drop_first | stats)" | tee -a "${RESULTS_FILE}"
    else
      ENC_MEAN[$steps]="n/a"
    fi
    if [[ -n "${DENOISE_TIMES}" ]]; then
      DENOISE_MEAN[$steps]=$(echo "${DENOISE_TIMES}" | drop_first | mean_only)
      echo "  denoise (sec, warm-up dropped): $(echo "${DENOISE_TIMES}" | drop_first | stats)" | tee -a "${RESULTS_FILE}"
    else
      DENOISE_MEAN[$steps]="n/a"
    fi
    if [[ -n "${DECODE_TIMES}" ]]; then
      DECODE_MEAN[$steps]=$(echo "${DECODE_TIMES}" | drop_first | mean_only)
      echo "  vae_decode (sec, warm-up dropped): $(echo "${DECODE_TIMES}" | drop_first | stats)" | tee -a "${RESULTS_FILE}"
    else
      DECODE_MEAN[$steps]="n/a"
    fi
    if [[ -n "${DIT_CACHE_SUMMARY}" ]]; then
      echo "  ${DIT_CACHE_SUMMARY}" | tee -a "${RESULTS_FILE}"
      DIT_RUNS[$steps]=$(echo "${DIT_CACHE_SUMMARY}" | grep -oE "dit_runs=[0-9]+" | cut -d'=' -f2)
      DIT_SKIPS[$steps]=$(echo "${DIT_CACHE_SUMMARY}" | grep -oE "skips=[0-9]+" | cut -d'=' -f2)
    fi

    CLIENT_MEAN[$steps]=$(grep -oE '"avg_ms":[^,]+' "${CLIENT_LOG}" | head -n 1 | cut -d':' -f2 | tr -d ' ')
    [[ -z "${CLIENT_MEAN[$steps]}" ]] && CLIENT_MEAN[$steps]="n/a"

    cleanup
  done

  {
    echo
    echo "===== summary (means) — variant=${variant} ====="
    printf '%-6s | %-12s | %-14s | %-12s | %-12s | %-12s | %-12s\n' \
      "steps" "client (ms)" "server (sec)" "encode (s)" "denoise (s)" "decode (s)" "dit_runs/skips"
    echo "-------+--------------+----------------+--------------+--------------+--------------+----------------"
    for steps in "${DENOISING_STEPS[@]}"; do
      printf '%-6s | %-12s | %-14s | %-12s | %-12s | %-12s | %s/%s\n' \
        "${steps}" "${CLIENT_MEAN[$steps]:-n/a}" "${SERVER_MEAN[$steps]:-n/a}" \
        "${ENC_MEAN[$steps]:-n/a}" "${DENOISE_MEAN[$steps]:-n/a}" "${DECODE_MEAN[$steps]:-n/a}" \
        "${DIT_RUNS[$steps]:-n/a}" "${DIT_SKIPS[$steps]:-n/a}"
    done
    echo
  } | tee -a "${RESULTS_FILE}"

  unset CLIENT_MEAN SERVER_MEAN ENC_MEAN DENOISE_MEAN DECODE_MEAN DIT_RUNS DIT_SKIPS
done

echo "Done. Results in: ${RESULTS_FILE}" | tee -a "${RESULTS_FILE}"
