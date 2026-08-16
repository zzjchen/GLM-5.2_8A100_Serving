#!/usr/bin/env bash

# Generate the matched OpenRouter control from byte-identical sealed manifests.
# No local GPU or vLLM server is used.

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
EVAL_CONFIG=${EVAL_CONFIG:-$PROJECT_ROOT/evaluation/configs/glm52_openrouter_control_32k.example.yaml}
SOURCE_RUN_DIR=${SOURCE_RUN_DIR:-}
RUN_DIR=${RUN_DIR:-}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-}
CONTROL_PILOT_REQUESTS=${CONTROL_PILOT_REQUESTS:-1}

usage() {
    cat <<'EOF'
Usage: bash evaluation/run_control.sh --source-run-dir PATH --run-dir PATH [options]

Required:
  --source-run-dir PATH  Completed self-served run containing sealed manifests
  --run-dir PATH         Distinct output directory for control artifacts

Options:
  --config PATH          OpenRouter control YAML configuration
  --concurrency N        Override configured generation concurrency
  --pilot-requests N     Provenance-validated prefix before the full run (default: 1)
  -h, --help             Show this help

OPENROUTER_API_KEY must be exported. The config determines the required three-
benchmark suite and pins model, provider, quantization, and fallback behavior.
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --source-run-dir) SOURCE_RUN_DIR=$2; shift 2 ;;
        --run-dir) RUN_DIR=$2; shift 2 ;;
        --config) EVAL_CONFIG=$2; shift 2 ;;
        --concurrency) EVAL_CONCURRENCY=$2; shift 2 ;;
        --pilot-requests) CONTROL_PILOT_REQUESTS=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$SOURCE_RUN_DIR" || -z "$RUN_DIR" ]]; then
    usage >&2
    exit 2
fi
if [[ "$SOURCE_RUN_DIR" != /* || "$RUN_DIR" != /* ]]; then
    echo "error: source and destination run directories must be absolute" >&2
    exit 2
fi
if [[ "$SOURCE_RUN_DIR" == "$RUN_DIR" ]]; then
    echo "error: the control run directory must differ from the self-served run" >&2
    exit 2
fi
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "error: OPENROUTER_API_KEY is required" >&2
    exit 2
fi
if [[ -n "$EVAL_CONCURRENCY" && ! "$EVAL_CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: concurrency must be a positive integer" >&2
    exit 2
fi
if [[ ! "$CONTROL_PILOT_REQUESTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: pilot requests must be a positive integer" >&2
    exit 2
fi

cd "$PROJECT_ROOT"
if [[ -n "${CONDA_SH:-}" ]]; then
    source "$CONDA_SH"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    echo "conda not found; export CONDA_SH=/path/to/conda.sh" >&2
    exit 2
fi
conda activate "${CONDA_ENV:-glm52-sm80}"

mapfile -t BENCHMARK_LIST < <(
    python -m evaluation.glm52_eval \
        --config "$EVAL_CONFIG" suite-benchmarks --plain
)
python -m evaluation.glm52_eval \
    --config "$EVAL_CONFIG" reuse-manifests \
    --source-run-dir "$SOURCE_RUN_DIR" \
    --run-dir "$RUN_DIR" \
    --benchmarks "${BENCHMARK_LIST[@]}"

PILOT_ARGS=(
    --config "$EVAL_CONFIG"
    generate
    --benchmark "${BENCHMARK_LIST[0]}"
    --run-dir "$RUN_DIR"
    --request-limit "$CONTROL_PILOT_REQUESTS"
)
if [[ -n "$EVAL_CONCURRENCY" ]]; then
    PILOT_ARGS+=(--concurrency "$EVAL_CONCURRENCY")
fi
python -m evaluation.glm52_eval "${PILOT_ARGS[@]}"
echo "Control routing provenance pilot passed."

generation_pids=()
generation_names=()
for benchmark_name in "${BENCHMARK_LIST[@]}"; do
    GENERATION_ARGS=(
        --config "$EVAL_CONFIG"
        generate
        --benchmark "$benchmark_name"
        --run-dir "$RUN_DIR"
    )
    if [[ -n "$EVAL_CONCURRENCY" ]]; then
        GENERATION_ARGS+=(--concurrency "$EVAL_CONCURRENCY")
    fi
    python -m evaluation.glm52_eval "${GENERATION_ARGS[@]}" &
    generation_pids+=("$!")
    generation_names+=("$benchmark_name")
done

generation_failed=0
for index in "${!generation_pids[@]}"; do
    if ! wait "${generation_pids[$index]}"; then
        echo "Control generation failed: ${generation_names[$index]}" >&2
        generation_failed=1
        for sibling_pid in "${generation_pids[@]}"; do
            kill "$sibling_pid" 2>/dev/null || true
        done
        break
    fi
done
if [[ "$generation_failed" -ne 0 ]]; then
    wait || true
    exit 1
fi

echo "Control generation complete: ${BENCHMARK_LIST[*]}"
echo "Run evaluation/run_postprocess.sh with the same RUN_DIR and EVAL_CONFIG."
