#!/usr/bin/env bash

# Start the validated eight-A100 service, run the standard speed sweep, and
# stop the service. This script is scheduler-neutral: run it directly on a
# machine or inside an allocation where eight A100 GPUs are already visible.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}

MODEL=${MODEL_PATH:-}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-39928}
SERVED_MODEL=${SERVED_MODEL:-GLM-5.2-AWQ-INT4}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
GPU_UTIL=${GPU_UTIL:-0.90}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
BENCH_CONCURRENCY=${BENCH_CONCURRENCY:-"1 2 4 8 16 32 64"}
PROMPT_TOKENS=${PROMPT_TOKENS:-512}
OUTPUT_TOKENS=${OUTPUT_TOKENS:-128}
READY_TIMEOUT=${READY_TIMEOUT:-2700}
OUTPUT_DIR=${OUTPUT_DIR:-}
RUN_ID=${RUN_ID:-$(date -u +%Y%m%d-%H%M%S)-$$}

usage() {
    cat <<'EOF'
Usage: bash scripts/serve_bench.sh [options]

Run on a host where eight A100 GPUs are already visible.

Options:
  --project-root PATH       Repository root (default: inferred from script)
  --model PATH              Local checkpoint/tokenizer path
  --host HOST               Listen host (default: 127.0.0.1)
  --port PORT               Listen port (default: 39928)
  --served-model NAME       Model ID exposed by the API
  --max-model-len N         Context ceiling (default: 32768)
  --gpu-util FRACTION       vLLM GPU memory utilization (default: 0.90)
  --max-num-seqs N          Maximum running sequences (default: 32)
  --concurrency LIST        Quoted space- or comma-separated client counts
  --prompt-tokens N         Benchmark prompt tokens (default: 512)
  --output-tokens N         Benchmark generated tokens (default: 128)
  --ready-timeout N         Startup timeout in seconds (default: 2700)
  --output-dir PATH         Logs and JSON result directory (default: logs/)
  --run-id ID               Safe filename tag (default: UTC timestamp and PID)
  -h, --help                Show this help

Environment equivalents:
  PROJECT_ROOT, MODEL_PATH, HOST, PORT, SERVED_MODEL, MAX_MODEL_LEN,
  GPU_UTIL, MAX_NUM_SEQS, BENCH_CONCURRENCY, PROMPT_TOKENS, OUTPUT_TOKENS,
  READY_TIMEOUT, OUTPUT_DIR, RUN_ID, CONDA_SH, CONDA_ENV, CUDA_HOME,
  GCC_ROOT, MPFR_ROOT, GMP_ROOT, MPC_ROOT, PYTHON_BIN.
EOF
}

require_value() {
    if (( $# < 2 )); then
        echo "error: $1 requires a value" >&2
        exit 2
    fi
}

while (( $# > 0 )); do
    case "$1" in
        --project-root) require_value "$@"; ROOT=$2; shift 2 ;;
        --model) require_value "$@"; MODEL=$2; shift 2 ;;
        --host) require_value "$@"; HOST=$2; shift 2 ;;
        --port) require_value "$@"; PORT=$2; shift 2 ;;
        --served-model) require_value "$@"; SERVED_MODEL=$2; shift 2 ;;
        --max-model-len) require_value "$@"; MAX_MODEL_LEN=$2; shift 2 ;;
        --gpu-util) require_value "$@"; GPU_UTIL=$2; shift 2 ;;
        --max-num-seqs) require_value "$@"; MAX_NUM_SEQS=$2; shift 2 ;;
        --concurrency) require_value "$@"; BENCH_CONCURRENCY=$2; shift 2 ;;
        --prompt-tokens) require_value "$@"; PROMPT_TOKENS=$2; shift 2 ;;
        --output-tokens) require_value "$@"; OUTPUT_TOKENS=$2; shift 2 ;;
        --ready-timeout) require_value "$@"; READY_TIMEOUT=$2; shift 2 ;;
        --output-dir) require_value "$@"; OUTPUT_DIR=$2; shift 2 ;;
        --run-id) require_value "$@"; RUN_ID=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

ROOT=$(cd "$ROOT" && pwd)
MODEL=${MODEL:-$ROOT/model}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/logs}
PYTHON_BIN=${PYTHON_BIN:-python}

for integer_value in "$PORT" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" \
    "$PROMPT_TOKENS" "$OUTPUT_TOKENS" "$READY_TIMEOUT"; do
    if [[ ! "$integer_value" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: expected a positive integer, got: $integer_value" >&2
        exit 2
    fi
done

BENCH_CONCURRENCY=${BENCH_CONCURRENCY//,/ }
read -r -a BENCH_CONCURRENCY_VALUES <<< "$BENCH_CONCURRENCY"
if (( ${#BENCH_CONCURRENCY_VALUES[@]} == 0 )); then
    echo "error: concurrency list is empty" >&2
    exit 2
fi
for concurrency_value in "${BENCH_CONCURRENCY_VALUES[@]}"; do
    if [[ ! "$concurrency_value" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: invalid concurrency value: $concurrency_value" >&2
        exit 2
    fi
done

# shellcheck source=scripts/runtime_env.sh
source "$SCRIPT_DIR/runtime_env.sh"
glm52_validate_run_id "$RUN_ID"
glm52_setup_runtime
glm52_require_commands "$PYTHON_BIN" vllm curl nvidia-smi
glm52_require_gpu_count 8

if [[ ! -d "$MODEL" ]]; then
    echo "error: model directory does not exist: $MODEL" >&2
    exit 2
fi
mkdir -p "$OUTPUT_DIR"

export MODEL
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-3600}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
export VLLM_USE_FLASHINFER_SAMPLER=0

echo "============================================================"
echo " GLM-5.2 AWQ-INT4 on 8x A100-80GB"
echo " host:       $(hostname)"
echo " run ID:     $RUN_ID"
echo " model:      $MODEL"
echo " endpoint:   http://$HOST:$PORT"
echo " context:    $MAX_MODEL_LEN"
echo " started:    $(date -Is)"
echo "============================================================"

nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

echo "--- environment ---"
"$PYTHON_BIN" - <<'PY'
import os

import torch
import transformers
import triton
import vllm
from transformers import AutoConfig

print("vllm", vllm.__version__)
print("transformers", transformers.__version__)
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("triton", triton.__version__)
print("gpus", torch.cuda.device_count())
print("cap", torch.cuda.get_device_capability(0))

config = AutoConfig.from_pretrained(
    os.environ["MODEL"],
    trust_remote_code=True,
    local_files_only=True,
)
assert config.model_type == "glm_moe_dsa", config.model_type
assert "GlmMoeDsaForCausalLM" in config.architectures, config.architectures
print("model config", type(config).__name__, config.architectures)
PY

SERVER_LOG=$OUTPUT_DIR/server-$RUN_ID.log
RESULTS_PATH=$OUTPUT_DIR/results-$RUN_ID.json
SERVER_PID=""

cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "--- shutting down server ---"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "--- launching vLLM (log: $SERVER_LOG) ---"
vllm serve "$MODEL" \
    --served-model-name "$SERVED_MODEL" \
    --tensor-parallel-size 8 \
    --disable-custom-all-reduce \
    --attention-backend TRITON_MLA_SPARSE \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --kv-cache-dtype auto \
    --no-async-scheduling \
    --trust-remote-code \
    --host "$HOST" \
    --port "$PORT" \
    >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "server PID: $SERVER_PID"

echo "--- waiting for server (up to ${READY_TIMEOUT}s) ---"
READY=0
WAIT_STARTED=$SECONDS
while (( SECONDS - WAIT_STARTED < READY_TIMEOUT )); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "error: server exited before readiness" >&2
        tail -60 "$SERVER_LOG"
        exit 1
    fi
    if curl -fsS --max-time 3 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
        echo "server ready after approximately $((SECONDS - WAIT_STARTED))s"
        READY=1
        break
    fi
    if (( (SECONDS - WAIT_STARTED) % 60 < 5 )); then
        echo "  [$((SECONDS - WAIT_STARTED))s] $(tail -1 "$SERVER_LOG" | cut -c1-140)"
    fi
    sleep 5
done
if (( READY != 1 )); then
    echo "error: timed out waiting for server" >&2
    tail -60 "$SERVER_LOG"
    exit 1
fi

echo "--- KV cache and memory reported by vLLM ---"
grep -iE "kv cache|gpu memory|memory profiling|graph captur|model weights take" \
    "$SERVER_LOG" | tail -20 || true
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

echo "--- coherence check ---"
curl -fsS "http://$HOST:$PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_MODEL\",\"prompt\":\"Explain in two sentences why mixture-of-experts models decouple parameter count from inference cost.\",\"max_tokens\":120,\"temperature\":0}" \
    | "$PYTHON_BIN" -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['text'])"

echo "--- benchmark ---"
echo "concurrency sweep: ${BENCH_CONCURRENCY_VALUES[*]}"
"$PYTHON_BIN" "$ROOT/scripts/benchmark.py" \
    --base-url "http://$HOST:$PORT" \
    --model "$MODEL" \
    --served-model "$SERVED_MODEL" \
    --prompt-tokens "$PROMPT_TOKENS" \
    --max-tokens "$OUTPUT_TOKENS" \
    --concurrency "${BENCH_CONCURRENCY_VALUES[@]}" \
    --out "$RESULTS_PATH"

echo "--- GPU memory after benchmark ---"
nvidia-smi --query-gpu=index,memory.used --format=csv
echo "results: $RESULTS_PATH"
echo "finished: $(date -Is)"
