#!/usr/bin/env bash

# Start the validated eight-A100 server and run evaluation stages 1-2 with one
# model load. This script is scheduler-neutral and resumable: run it on a host
# where eight A100 GPUs are already visible.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}

EVAL_CONFIG=${EVAL_CONFIG:-}
MODEL_PATH=${MODEL_PATH:-}
RUN_DIR=${RUN_DIR:-}
BENCHMARKS=${BENCHMARKS:-${BENCHMARK:-}}
SERVER_HOST=${SERVER_HOST:-127.0.0.1}
SERVER_PORT=${SERVER_PORT:-39928}
SERVED_MODEL=${SERVED_MODEL:-GLM-5.2-AWQ-INT4}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
GPU_UTIL=${GPU_UTIL:-0.90}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
PILOT_BENCHMARK=${PILOT_BENCHMARK:-}
PILOT_REQUESTS=${PILOT_REQUESTS:-30}
PILOT_MAX_TRUNCATIONS=${PILOT_MAX_TRUNCATIONS:-1}
EVAL_LIMIT=${EVAL_LIMIT:-}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-}
READY_TIMEOUT=${READY_TIMEOUT:-2700}
OUTPUT_DIR=${OUTPUT_DIR:-}
SERVER_LOG=${SERVER_LOG:-}
RUN_ID=${RUN_ID:-$(date -u +%Y%m%d-%H%M%S)-$$}
PYTHON_BIN=${PYTHON_BIN:-python}

usage() {
    cat <<'EOF'
Usage: bash evaluation/run_generation.sh --run-dir PATH [options]

Run on a host where eight A100 GPUs are already visible. Completed request IDs
are skipped when the same run directory and manifests are reused.

Required:
  --run-dir ABSOLUTE_PATH   Durable output directory for resumable artifacts

Options:
  --benchmarks LIST          Override the config's required benchmark suite
  --benchmark NAME          Single-benchmark alias for --benchmarks
  --config PATH             Evaluation YAML configuration
  --model PATH              Local checkpoint/tokenizer path
  --project-root PATH       Repository root (default: inferred from script)
  --host HOST               Local server host (default: 127.0.0.1)
  --port PORT               Local server port (default: 39928)
  --served-model NAME       Model ID exposed by the API
  --max-model-len N         Service context ceiling (default: 32768)
  --gpu-util FRACTION       vLLM GPU memory utilization (default: 0.90)
  --max-num-seqs N          Maximum running sequences (default: 32)
  --pilot-benchmark NAME    Run a prefix safety pilot before the full suite
  --pilot-requests N        Pilot prefix size (default: 30)
  --pilot-max-truncations N Maximum pilot cap hits (default: 1)
  --limit N                 Deliberately build limited smoke-test manifests
  --concurrency N           Override configured generation concurrency
  --ready-timeout N         Server startup timeout in seconds (default: 2700)
  --output-dir PATH         Server log directory (default: logs/)
  --server-log PATH         Exact server log path
  --run-id ID               Safe server-log tag (default: timestamp and PID)
  --python PATH             Python executable (default: python)
  -h, --help                Show this help

Environment variables with the uppercase names shown above are equivalent.
CONDA_SH and CONDA_ENV optionally activate the environment. CUDA_HOME,
GCC_ROOT, MPFR_ROOT, GMP_ROOT, and MPC_ROOT optionally configure Triton JIT.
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
        --benchmarks) require_value "$@"; BENCHMARKS=$2; shift 2 ;;
        --benchmark) require_value "$@"; BENCHMARKS=$2; shift 2 ;;
        --run-dir) require_value "$@"; RUN_DIR=$2; shift 2 ;;
        --config) require_value "$@"; EVAL_CONFIG=$2; shift 2 ;;
        --model) require_value "$@"; MODEL_PATH=$2; shift 2 ;;
        --project-root) require_value "$@"; PROJECT_ROOT=$2; shift 2 ;;
        --host) require_value "$@"; SERVER_HOST=$2; shift 2 ;;
        --port) require_value "$@"; SERVER_PORT=$2; shift 2 ;;
        --served-model) require_value "$@"; SERVED_MODEL=$2; shift 2 ;;
        --max-model-len) require_value "$@"; MAX_MODEL_LEN=$2; shift 2 ;;
        --gpu-util) require_value "$@"; GPU_UTIL=$2; shift 2 ;;
        --max-num-seqs) require_value "$@"; MAX_NUM_SEQS=$2; shift 2 ;;
        --pilot-benchmark) require_value "$@"; PILOT_BENCHMARK=$2; shift 2 ;;
        --pilot-requests) require_value "$@"; PILOT_REQUESTS=$2; shift 2 ;;
        --pilot-max-truncations) require_value "$@"; PILOT_MAX_TRUNCATIONS=$2; shift 2 ;;
        --limit) require_value "$@"; EVAL_LIMIT=$2; shift 2 ;;
        --concurrency) require_value "$@"; EVAL_CONCURRENCY=$2; shift 2 ;;
        --ready-timeout) require_value "$@"; READY_TIMEOUT=$2; shift 2 ;;
        --output-dir) require_value "$@"; OUTPUT_DIR=$2; shift 2 ;;
        --server-log) require_value "$@"; SERVER_LOG=$2; shift 2 ;;
        --run-id) require_value "$@"; RUN_ID=$2; shift 2 ;;
        --python) require_value "$@"; PYTHON_BIN=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$RUN_DIR" ]]; then
    echo "error: --run-dir is required" >&2
    usage >&2
    exit 2
fi
if [[ "$RUN_DIR" != /* ]]; then
    echo "error: --run-dir must be absolute so restarts resolve the same artifacts" >&2
    exit 2
fi

PROJECT_ROOT=$(cd "$PROJECT_ROOT" && pwd)
EVAL_CONFIG=${EVAL_CONFIG:-$PROJECT_ROOT/evaluation/configs/glm52_awq_32k_high.example.yaml}
MODEL_PATH=${MODEL_PATH:-$PROJECT_ROOT/model}
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_ROOT/logs}
[[ "$EVAL_CONFIG" == /* ]] || EVAL_CONFIG=$PROJECT_ROOT/$EVAL_CONFIG
[[ "$MODEL_PATH" == /* ]] || MODEL_PATH=$PROJECT_ROOT/$MODEL_PATH
[[ "$OUTPUT_DIR" == /* ]] || OUTPUT_DIR=$PROJECT_ROOT/$OUTPUT_DIR
SERVER_LOG=${SERVER_LOG:-$OUTPUT_DIR/eval-server-$RUN_ID.log}
[[ "$SERVER_LOG" == /* ]] || SERVER_LOG=$PROJECT_ROOT/$SERVER_LOG

for integer_value in "$SERVER_PORT" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" \
    "$PILOT_REQUESTS" "$READY_TIMEOUT"; do
    if [[ ! "$integer_value" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: expected a positive integer, got: $integer_value" >&2
        exit 2
    fi
done
if [[ ! "$PILOT_MAX_TRUNCATIONS" =~ ^[0-9]+$ ]]; then
    echo "error: --pilot-max-truncations must be a nonnegative integer" >&2
    exit 2
fi
for optional_integer in "$EVAL_LIMIT" "$EVAL_CONCURRENCY"; do
    if [[ -n "$optional_integer" && ! "$optional_integer" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: limit and concurrency must be positive integers" >&2
        exit 2
    fi
done

# shellcheck source=scripts/runtime_env.sh
source "$PROJECT_ROOT/scripts/runtime_env.sh"
glm52_validate_run_id "$RUN_ID"
glm52_setup_runtime
glm52_require_commands "$PYTHON_BIN" vllm curl
glm52_require_gpu_count 8
cd "$PROJECT_ROOT"

if [[ ! -f "$EVAL_CONFIG" ]]; then
    echo "error: evaluation config does not exist: $EVAL_CONFIG" >&2
    exit 2
fi
if [[ ! -d "$MODEL_PATH" ]]; then
    echo "error: model directory does not exist: $MODEL_PATH" >&2
    exit 2
fi
if [[ -z "$BENCHMARKS" ]]; then
    mapfile -t BENCHMARK_LIST < <(
        "$PYTHON_BIN" -m evaluation.glm52_eval \
            --config "$EVAL_CONFIG" suite-benchmarks --plain
    )
else
    BENCHMARKS=${BENCHMARKS//,/ }
    BENCHMARKS=${BENCHMARKS//:/ }
    read -r -a BENCHMARK_LIST <<< "$BENCHMARKS"
fi
if (( ${#BENCHMARK_LIST[@]} == 0 )); then
    echo "error: benchmark list is empty" >&2
    exit 2
fi
for benchmark_name in "${BENCHMARK_LIST[@]}"; do
    case "$benchmark_name" in
        hle|aime_2026|hmmt_feb_2026|gpqa_diamond|mmlu_pro|simpleqa_verified) ;;
        *) echo "error: unsupported benchmark: $benchmark_name" >&2; exit 2 ;;
    esac
done

if [[ -n "$PILOT_BENCHMARK" ]]; then
    PILOT_FOUND=0
    for benchmark_name in "${BENCHMARK_LIST[@]}"; do
        [[ "$benchmark_name" == "$PILOT_BENCHMARK" ]] && PILOT_FOUND=1
    done
    if (( PILOT_FOUND != 1 )); then
        echo "error: --pilot-benchmark must also appear in the selected suite" >&2
        exit 2
    fi
fi
mkdir -p "$RUN_DIR" "$OUTPUT_DIR" "$(dirname "$SERVER_LOG")"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-3600}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
export VLLM_USE_FLASHINFER_SAMPLER=0
export GLM_BASE_URL=http://$SERVER_HOST:$SERVER_PORT/v1

echo "benchmarks: ${BENCHMARK_LIST[*]}"
echo "run directory: $RUN_DIR"
echo "config: $EVAL_CONFIG"
echo "model: $MODEL_PATH"
echo "server log: $SERVER_LOG"

for benchmark_name in "${BENCHMARK_LIST[@]}"; do
    MANIFEST=$RUN_DIR/$benchmark_name/manifest.jsonl
    if [[ ! -f "$MANIFEST" ]]; then
        MANIFEST_ARGS=(
            --config "$EVAL_CONFIG" manifest
            --benchmark "$benchmark_name"
            --run-dir "$RUN_DIR"
        )
        [[ -n "$EVAL_LIMIT" ]] && MANIFEST_ARGS+=(--limit "$EVAL_LIMIT")
        "$PYTHON_BIN" -m evaluation.glm52_eval "${MANIFEST_ARGS[@]}"
    fi
done

SERVER_PROCESS=""
cleanup() {
    if [[ -n "$SERVER_PROCESS" ]] && kill -0 "$SERVER_PROCESS" 2>/dev/null; then
        echo "stopping evaluation server"
        kill "$SERVER_PROCESS" 2>/dev/null || true
        wait "$SERVER_PROCESS" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

vllm serve "$MODEL_PATH" \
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
    --host "$SERVER_HOST" \
    --port "$SERVER_PORT" \
    >"$SERVER_LOG" 2>&1 &
SERVER_PROCESS=$!

READY=0
WAIT_STARTED=$SECONDS
while (( SECONDS - WAIT_STARTED < READY_TIMEOUT )); do
    if ! kill -0 "$SERVER_PROCESS" 2>/dev/null; then
        echo "error: evaluation server exited before readiness" >&2
        tail -80 "$SERVER_LOG"
        exit 1
    fi
    if curl -fsS --max-time 3 "http://$SERVER_HOST:$SERVER_PORT/health" >/dev/null; then
        READY=1
        break
    fi
    if (( (SECONDS - WAIT_STARTED) % 60 < 5 )); then
        echo "waiting for server: $((SECONDS - WAIT_STARTED)) seconds"
    fi
    sleep 5
done
if (( READY != 1 )); then
    echo "error: timed out waiting for evaluation server" >&2
    tail -80 "$SERVER_LOG"
    exit 1
fi

if [[ -n "$PILOT_BENCHMARK" ]]; then
    echo "starting $PILOT_REQUESTS-request pilot for $PILOT_BENCHMARK"
    PILOT_GENERATION_ARGS=(
        --config "$EVAL_CONFIG" generate
        --benchmark "$PILOT_BENCHMARK"
        --run-dir "$RUN_DIR"
        --request-limit "$PILOT_REQUESTS"
    )
    [[ -n "$EVAL_CONCURRENCY" ]] && \
        PILOT_GENERATION_ARGS+=(--concurrency "$EVAL_CONCURRENCY")
    "$PYTHON_BIN" -m evaluation.glm52_eval "${PILOT_GENERATION_ARGS[@]}"
    "$PYTHON_BIN" -m evaluation.glm52_eval --config "$EVAL_CONFIG" pilot-check \
        --benchmark "$PILOT_BENCHMARK" \
        --run-dir "$RUN_DIR" \
        --requests "$PILOT_REQUESTS" \
        --max-truncations "$PILOT_MAX_TRUNCATIONS"
    echo "pilot passed; continuing with the same loaded server"
fi

for benchmark_name in "${BENCHMARK_LIST[@]}"; do
    echo "starting generation for $benchmark_name"
    GENERATION_ARGS=(
        --config "$EVAL_CONFIG" generate
        --benchmark "$benchmark_name"
        --run-dir "$RUN_DIR"
    )
    [[ -n "$EVAL_CONCURRENCY" ]] && \
        GENERATION_ARGS+=(--concurrency "$EVAL_CONCURRENCY")
    "$PYTHON_BIN" -m evaluation.glm52_eval "${GENERATION_ARGS[@]}"
done

echo "generation complete for: ${BENCHMARK_LIST[*]}"
echo "run evaluation/run_postprocess.sh on a CPU host for scoring and reports"
