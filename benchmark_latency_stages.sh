#!/usr/bin/env bash
# Benchmark inference latency of the ALOHA deploy server with full
# stage breakdown across denoising step counts.
#
# What this records per setting (num_denoising_steps_action in {10,5,2,1}):
#
#   CLIENT side (HTTP wall-clock, ms):
#     The full POST round-trip measured in benchmark_query.py.
#     Includes JSON encode/decode + TCP + everything below.
#
#   SERVER side (Action query time, sec):
#     time.time() around get_action() in deploy.py:385.
#     No HTTP, no JSON; the whole inference path on the server.
#
#   STAGE breakdown (sec, GPU-synced):
#     vae_encode  - tokenizer encode of the input image sequence.
#     denoise     - the diffusion sampler loop (the only stage that
#                   scales with num_denoising_steps_action).
#     vae_decode  - n/a in the action-only path; will appear if/when
#                   future-state image prediction is enabled.
#
#   Stage timings come from BENCHMARK_STAGE_TIMING=1 instrumentation
#   in policy_video2world_model.py / policy_text2world_model.py /
#   cosmos_utils.py — torch.cuda.synchronize() wraps each stage so the
#   numbers reflect real GPU work, not async dispatch.
#
# The first query of every run is treated as warm-up and discarded.

set -uo pipefail

USE_JPEG=false
USE_TORCH_COMPILE=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --jpeg)             USE_JPEG=true;           shift ;;
    --no-jpeg)          USE_JPEG=false;          shift ;;
    --torch-compile)    USE_TORCH_COMPILE=true;  shift ;;
    --no-torch-compile) USE_TORCH_COMPILE=false; shift ;;
    -h|--help)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

# Build a tag for the results filename and labels.
TAG_PARTS=("stages")
$USE_JPEG          && TAG_PARTS+=("jpeg")
$USE_TORCH_COMPILE && TAG_PARTS+=("compile")
TAG=$(IFS='_'; echo "${TAG_PARTS[*]}")

DENOISING_STEPS=(10 5 2 1)
SERVER_PORT=8777
SERVER_HOST=127.0.0.1
SERVER_READY_TIMEOUT=900
PORT_FREE_TIMEOUT=60
RESULTS_FILE="${RESULTS_FILE:-latency_results_${TAG}.txt}"
LOG_DIR="${LOG_DIR:-./benchmark_logs_${TAG}}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
QUERY_SCRIPT="${SCRIPT_DIR}/benchmark_query.py"
mkdir -p "${LOG_DIR}"

if [[ ! -f "${QUERY_SCRIPT}" ]]; then
  echo "Missing query script: ${QUERY_SCRIPT}" >&2
  exit 1
fi

# Note: BENCHMARK_STAGE_TIMING=1 is always set below — that's the whole point
# of this script.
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
$USE_JPEG && DEPLOY_CMD+=( --use_jpeg_compression True )

# Server-side env vars to set when launching deploy.py.
SERVER_ENV=( BENCHMARK_STAGE_TIMING=1 )
$USE_TORCH_COMPILE && SERVER_ENV+=( BENCHMARK_TORCH_COMPILE=1 )

CLIENT_CMD=(
  uv run --no-project --python 3.10
  --with requests --with numpy
  python "${QUERY_SCRIPT}"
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

port_in_use() {
  ( exec 9<>"/dev/tcp/${SERVER_HOST}/${SERVER_PORT}" ) 2>/dev/null
}

wait_port_free() {
  local start=$(date +%s) elapsed
  while port_in_use; do
    elapsed=$(( $(date +%s) - start ))
    if (( elapsed > PORT_FREE_TIMEOUT )); then
      echo "  ! port ${SERVER_PORT} still in use after ${PORT_FREE_TIMEOUT}s" >&2
      return 1
    fi
    if (( elapsed > 0 && elapsed % 5 == 0 )); then
      echo "    ... port still busy (${elapsed}s elapsed)" >&2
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
    if (( elapsed > 0 && elapsed % 15 == 0 )); then
      echo "    ... still waiting for server (${elapsed}s elapsed)" >&2
    fi
    sleep 3
  done
}

# mean/min/max/std over stdin (one number per line). Empty -> "n/a".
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

{
  echo "ALOHA deploy stage-latency benchmark"
  echo "Config: jpeg=${USE_JPEG}  torch_compile=${USE_TORCH_COMPILE}  (tag=${TAG})"
  echo "Date: $(date -Iseconds)"
  echo "Host: $(hostname)"
  echo "Settings: denoising steps = ${DENOISING_STEPS[*]} (1 warm-up + 5 timed each)"
  echo "Reports: client HTTP (ms), server Action query (sec), and per-stage GPU-synced timings (sec)."
  echo
} | tee "${RESULTS_FILE}"

if pgrep -f "${DEPLOY_PROC_PATTERN}" >/dev/null 2>&1; then
  echo "Detected leftover deploy.py process(es) from a previous run; killing them..."
  kill_deploy_procs
fi

declare -A CLIENT_MEAN
declare -A SERVER_MEAN
declare -A ENC_MEAN
declare -A DENOISE_MEAN
declare -A DECODE_MEAN

for steps in "${DENOISING_STEPS[@]}"; do
  echo "===== num_denoising_steps_action=${steps} (jpeg=${USE_JPEG}, compile=${USE_TORCH_COMPILE}) =====" | tee -a "${RESULTS_FILE}"

  server_log="${LOG_DIR}/server_steps${steps}.log"
  client_log="${LOG_DIR}/client_steps${steps}.log"

  echo "  ensuring port ${SERVER_PORT} is free ..."
  if ! wait_port_free; then
    echo "  port did not become free; skipping" | tee -a "${RESULTS_FILE}"
    continue
  fi

  echo "  starting server (log: ${server_log}) ..."
  # Always emit [stage_timing] lines (BENCHMARK_STAGE_TIMING=1 in SERVER_ENV).
  # setsid keeps the server in its own process group so cleanup can kill
  # the whole tree.
  env "${SERVER_ENV[@]}" setsid "${DEPLOY_CMD[@]}" \
      --num_denoising_steps_action "${steps}" \
      > "${server_log}" 2>&1 &
  SERVER_PGID=$!

  if ! wait_for_server; then
    echo "  server did not come up; skipping this setting" | tee -a "${RESULTS_FILE}"
    echo "  --- last 30 lines of server log ---" | tee -a "${RESULTS_FILE}"
    tail -n 30 "${server_log}" | tee -a "${RESULTS_FILE}"
    cleanup
    sleep 2
    continue
  fi
  echo "  server ready"

  server_baseline_lines=$(wc -l < "${server_log}")

  echo "  running benchmark_query.py (1 warm-up + 5 timed) ..."
  if ! "${CLIENT_CMD[@]}" "${steps}" "${SERVER_PORT}" 2>&1 \
        | tee "${client_log}" \
        | sed 's/^/    [client] /'; then
    echo "  client run failed; see ${client_log}" | tee -a "${RESULTS_FILE}"
    cleanup
    sleep 2
    continue
  fi

  # Slice the server log for this run only.
  run_log=$(tail -n +"$((server_baseline_lines + 1))" "${server_log}")

  mapfile -t srv_times    < <(echo "${run_log}" | grep -oE 'Action query time = [0-9.]+ sec' | awk '{print $5}')
  mapfile -t enc_times    < <(echo "${run_log}" | grep -oE '\[stage_timing\] vae_encode = [0-9.]+ sec' | awk '{print $4}')
  mapfile -t denoise_times< <(echo "${run_log}" | grep -oE '\[stage_timing\] denoise = [0-9.]+ sec' | awk '{print $4}')
  mapfile -t decode_times < <(echo "${run_log}" | grep -oE '\[stage_timing\] vae_decode = [0-9.]+ sec' | awk '{print $4}')

  # Drop warm-up (first occurrence per series).
  srv_measured=("${srv_times[@]:1}")
  enc_measured=("${enc_times[@]:1}")
  denoise_measured=("${denoise_times[@]:1}")
  decode_measured=("${decode_times[@]:1}")

  client_json=$(grep '^JSON_RESULT:' "${client_log}" | tail -n1 | sed 's/^JSON_RESULT://')
  cli_mean=""
  if [[ -n "${client_json}" ]]; then
    cli_mean=$(echo "${client_json}" | sed -n 's/.*"avg_ms": *\([0-9.]*\).*/\1/p')
  fi

  # Compute per-stage stats *outside* the upcoming `| tee` pipe — assignments
  # inside that pipe run in a subshell and would never reach the parent shell,
  # leaving the final summary table all "n/a".
  srv_stats=""
  enc_stats=""
  denoise_stats=""
  decode_stats=""
  if (( ${#srv_measured[@]} > 0 )); then
    srv_stats=$(printf '%s\n' "${srv_measured[@]}" | stats)
    SERVER_MEAN[$steps]=$(printf '%s\n' "${srv_measured[@]}" | mean_only)
  fi
  if (( ${#enc_measured[@]} > 0 )); then
    enc_stats=$(printf '%s\n' "${enc_measured[@]}" | stats)
    ENC_MEAN[$steps]=$(printf '%s\n' "${enc_measured[@]}" | mean_only)
  fi
  if (( ${#denoise_measured[@]} > 0 )); then
    denoise_stats=$(printf '%s\n' "${denoise_measured[@]}" | stats)
    DENOISE_MEAN[$steps]=$(printf '%s\n' "${denoise_measured[@]}" | mean_only)
  fi
  if (( ${#decode_measured[@]} > 0 )); then
    decode_stats=$(printf '%s\n' "${decode_measured[@]}" | stats)
    DECODE_MEAN[$steps]=$(printf '%s\n' "${decode_measured[@]}" | mean_only)
  fi
  [[ -n "${cli_mean}" ]] && CLIENT_MEAN[$steps]="${cli_mean}"

  {
    echo "  -- client HTTP wall-clock (ms) --"
    echo "     ${client_json:-<no JSON_RESULT>}"

    echo "  -- server Action query time (sec, warm-up dropped) --"
    [[ ${#srv_times[@]} -ge 1 ]] && echo "     warm-up: ${srv_times[0]} s"
    echo "     measured: ${srv_measured[*]:-<none>}"
    [[ -n "${srv_stats}" ]] && echo "     ${srv_stats} (sec)"

    echo "  -- vae_encode (sec, warm-up dropped) --"
    [[ ${#enc_times[@]} -ge 1 ]] && echo "     warm-up: ${enc_times[0]} s"
    echo "     measured: ${enc_measured[*]:-<none>}"
    [[ -n "${enc_stats}" ]] && echo "     ${enc_stats} (sec)"

    echo "  -- denoise (sec, warm-up dropped) --"
    [[ ${#denoise_times[@]} -ge 1 ]] && echo "     warm-up: ${denoise_times[0]} s"
    echo "     measured: ${denoise_measured[*]:-<none>}"
    [[ -n "${denoise_stats}" ]] && echo "     ${denoise_stats} (sec)"

    echo "  -- vae_decode (sec, warm-up dropped) --"
    if (( ${#decode_times[@]} == 0 )); then
      echo "     n/a (action path does not invoke model.decode)"
    else
      echo "     warm-up: ${decode_times[0]} s"
      echo "     measured: ${decode_measured[*]:-<none>}"
      [[ -n "${decode_stats}" ]] && echo "     ${decode_stats} (sec)"
    fi
    echo
  } | tee -a "${RESULTS_FILE}"

  cleanup
  sleep 2
done

# Summary table.
{
  echo "===== summary (means) — jpeg=${USE_JPEG}, compile=${USE_TORCH_COMPILE} ====="
  printf '%-6s | %-12s | %-14s | %-12s | %-12s | %-12s\n' \
    "steps" "client (ms)" "server (sec)" "encode (s)" "denoise (s)" "decode (s)"
  printf '%-6s-+-%-12s-+-%-14s-+-%-12s-+-%-12s-+-%-12s\n' \
    "------" "------------" "--------------" "------------" "------------" "------------"
  for steps in "${DENOISING_STEPS[@]}"; do
    printf '%-6s | %-12s | %-14s | %-12s | %-12s | %-12s\n' \
      "${steps}" \
      "${CLIENT_MEAN[$steps]:-n/a}" \
      "${SERVER_MEAN[$steps]:-n/a}" \
      "${ENC_MEAN[$steps]:-n/a}" \
      "${DENOISE_MEAN[$steps]:-n/a}" \
      "${DECODE_MEAN[$steps]:-n/a}"
  done

  echo
  echo "Linear fit on denoise mean over (N, denoise_mean) — should give a clean per-step cost:"
  for steps in "${DENOISING_STEPS[@]}"; do
    [[ -n "${DENOISE_MEAN[$steps]:-}" ]] && echo "${steps} ${DENOISE_MEAN[$steps]}"
  done | awk '
    { x[NR]=$1; y[NR]=$2; sx+=$1; sy+=$2; sxx+=$1*$1; sxy+=$1*$2; n++ }
    END {
      if (n < 2) { print "  (need >=2 points)"; exit }
      m = (n*sxy - sx*sy) / (n*sxx - sx*sx)
      b = (sy - m*sx) / n
      printf "  per-step ~= %.4f s   constant ~= %.4f s\n", m, b
    }'
} | tee -a "${RESULTS_FILE}"

echo "Done. Results written to ${RESULTS_FILE}"
