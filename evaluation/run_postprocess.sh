#!/usr/bin/env bash

# Score, report, and consolidate a completed generation suite. This stage uses
# no local GPU. It is safe to rerun: successful score IDs are skipped, judge
# failures are retried, and reports are atomically replaced from verified data.

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
EVAL_CONFIG=${EVAL_CONFIG:-$PROJECT_ROOT/evaluation/configs/glm52_awq_32k_high.example.yaml}
: "${RUN_DIR:?set RUN_DIR to the absolute generation run directory}"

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

BENCHMARKS=${BENCHMARKS:-}
if [[ -z "$BENCHMARKS" ]]; then
    mapfile -t BENCHMARK_LIST < <(
        python -m evaluation.glm52_eval \
            --config "$EVAL_CONFIG" suite-benchmarks --plain
    )
else
    BENCHMARKS=${BENCHMARKS//,/ }
    BENCHMARKS=${BENCHMARKS//:/ }
    read -r -a BENCHMARK_LIST <<< "$BENCHMARKS"
fi
if [[ ${#BENCHMARK_LIST[@]} -eq 0 ]]; then
    echo "No benchmarks were supplied" >&2
    exit 2
fi

mapfile -t EXPECTED_BENCHMARKS < <(
    python -m evaluation.glm52_eval \
        --config "$EVAL_CONFIG" suite-benchmarks --plain
)
COMPLETE_SUITE_SELECTED=0
if [[ ${#BENCHMARK_LIST[@]} -eq ${#EXPECTED_BENCHMARKS[@]} ]]; then
    COMPLETE_SUITE_SELECTED=1
    for expected_benchmark in "${EXPECTED_BENCHMARKS[@]}"; do
        found=0
        for selected_benchmark in "${BENCHMARK_LIST[@]}"; do
            if [[ "$selected_benchmark" == "$expected_benchmark" ]]; then
                found=1
                break
            fi
        done
        if [[ "$found" -ne 1 ]]; then
            COMPLETE_SUITE_SELECTED=0
            break
        fi
    done
fi

JUDGE_REQUIRED=0
REASONING_JUDGE_REQUIRED=0
SIMPLEQA_JUDGE_REQUIRED=0
for benchmark_name in "${BENCHMARK_LIST[@]}"; do
    case "$benchmark_name" in
        aime_2026|hmmt_feb_2026|hle|simpleqa_verified) ;;
        gpqa_diamond|mmlu_pro) ;;
        *)
            echo "Unsupported benchmark: $benchmark_name" >&2
            exit 2
            ;;
    esac
done

score_metadata_complete() {
    python -c '
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
try:
    metadata = json.loads(path.read_text())
except (OSError, json.JSONDecodeError):
    raise SystemExit(1)
raise SystemExit(0 if metadata.get("complete") is True else 1)
' "$1"
}

# Completed judge artifacts are revalidated and re-reported fully offline.
# Only an unfinished selected scorer may resolve credentials or issue calls.
for benchmark_name in "${BENCHMARK_LIST[@]}"; do
    score_metadata=$RUN_DIR/$benchmark_name/scores.jsonl.meta.json
    if score_metadata_complete "$score_metadata"; then
        continue
    fi
    case "$benchmark_name" in
        aime_2026|hmmt_feb_2026|hle)
            JUDGE_REQUIRED=1
            REASONING_JUDGE_REQUIRED=1
            ;;
        simpleqa_verified)
            JUDGE_REQUIRED=1
            SIMPLEQA_JUDGE_REQUIRED=1
            ;;
    esac
done
if [[ "$JUDGE_REQUIRED" -eq 1 && -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "OPENROUTER_API_KEY is required for unfinished judge-scored benchmarks" >&2
    exit 2
fi

JUDGE_LIST=()
if [[ "$REASONING_JUDGE_REQUIRED" -eq 1 ]]; then
    JUDGE_LIST+=(reasoning)
fi
if [[ "$SIMPLEQA_JUDGE_REQUIRED" -eq 1 ]]; then
    JUDGE_LIST+=(simpleqa)
fi
if [[ ${#JUDGE_LIST[@]} -gt 0 ]]; then
    python -m evaluation.glm52_eval \
        --config "$EVAL_CONFIG" judge-preflight \
        --judges "${JUDGE_LIST[@]}"
fi

for benchmark_name in "${BENCHMARK_LIST[@]}"; do
    generation_metadata=$RUN_DIR/$benchmark_name/generations.jsonl.meta.json
    python -c '
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"missing generation metadata: {path}")
metadata = json.loads(path.read_text())
if metadata.get("complete") is not True:
    raise SystemExit(f"generation is incomplete: {path}")
' "$generation_metadata"

    echo "Starting scoring for $benchmark_name"
    python -m evaluation.glm52_eval \
        --config "$EVAL_CONFIG" score \
        --benchmark "$benchmark_name" \
        --run-dir "$RUN_DIR"

    echo "Building report for $benchmark_name"
    python -m evaluation.glm52_eval \
        --config "$EVAL_CONFIG" report \
        --benchmark "$benchmark_name" \
        --run-dir "$RUN_DIR"
done

CAMPAIGN_ARGS=(
    --config "$EVAL_CONFIG"
    campaign-report
    --run-dir "$RUN_DIR"
    --benchmarks "${BENCHMARK_LIST[@]}"
)
if [[ "$COMPLETE_SUITE_SELECTED" -eq 1 ]]; then
    CAMPAIGN_ARGS+=(--require-complete-suite)
fi
python -m evaluation.glm52_eval "${CAMPAIGN_ARGS[@]}"

echo "Campaign postprocessing complete: $RUN_DIR/campaign_report"
