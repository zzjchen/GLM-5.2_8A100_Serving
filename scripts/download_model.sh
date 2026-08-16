#!/usr/bin/env bash
# Download the pinned cyankiwi/GLM-5.2-AWQ-INT4 checkpoint (~442 GiB)
# from hf-mirror.com.
#
# WHY THIS SCRIPT LOOKS THE WAY IT DOES (learned the hard way, 2026-08-05):
#
#   1. HF_HUB_DISABLE_XET=1 is MANDATORY.
#      Without it, hf resolves metadata via HF_ENDPOINT (hf-mirror) but then
#      redirects the actual bytes to the Xet CDN at us.aws.cdn.hf.co, which
#      ignores HF_ENDPOINT entirely. That path is unreachable/slow here and its
#      presigned URLs expire mid-transfer, producing:
#         "403 Forbidden ... Auth failed: credentials expired"
#      The first run stalled at 38.5% with a hung worker holding 0s of CPU time
#      for ~12 h. Disabling Xet forces plain HTTPS range GETs through the mirror.
#
#   2. --max-workers 8 (was 16).
#      16 concurrent streams caused repeated read timeouts against the mirror.
#
#   3. Per-attempt watchdog.
#      hf can wedge forever inside its own retry loop. If model/ stops growing
#      for STALL_LIMIT seconds we kill the child and let the outer loop resume.
#      Downloads are resumable, so a kill is cheap and never loses a full shard.
#
#   4. The cluster proxy is stripped for THIS PROCESS TREE ONLY. It throttles to
#      ~600 KB/s. Global proxy config is deliberately left untouched.

set -uo pipefail

REPO="cyankiwi/GLM-5.2-AWQ-INT4"
REVISION=${MODEL_REVISION:-956f4d228e36c95f66a80058fe64b69af67360ca}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${MODEL_PATH:-$ROOT/model}
LOG=${DOWNLOAD_LOG:-$ROOT/logs/download.log}

STALL_LIMIT=600      # kill child after this many seconds of zero growth
POLL=60              # growth check interval

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Usage: bash scripts/download_model.sh

Environment overrides:
  MODEL_REVISION  Hugging Face commit/tag (default: validated pinned commit)
  MODEL_PATH      Destination directory (default: repository model/)
  DOWNLOAD_LOG    Log path (default: repository logs/download.log)
  HF_ENDPOINT     Hub endpoint (default: https://hf-mirror.com)
  CONDA_SH        Optional path to conda.sh
  CONDA_ENV       Conda environment name (default: glm52-sm80)
EOF
    exit 0
fi
if [[ $# -ne 0 ]]; then
    echo "Unknown argument: $1 (use --help)" >&2
    exit 2
fi

if [[ -n "${CONDA_SH:-}" ]]; then
    # Optional non-interactive setup; normal use activates glm52-sm80 first.
    source "$CONDA_SH"
    conda activate "${CONDA_ENV:-glm52-sm80}"
fi
if ! command -v hf >/dev/null 2>&1; then
    echo "Hugging Face CLI not found; activate an environment containing huggingface_hub" >&2
    exit 2
fi

# ── strip proxy for this process tree only ────────────────────────────────
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1          # see note 1 -- do not remove
export HF_HUB_ENABLE_HF_TRANSFER=0   # hf_transfer not installed
export HF_HUB_DOWNLOAD_TIMEOUT=30

mkdir -p "$DEST" "$(dirname "$LOG")"

size_of() { du -sb "$DEST" 2>/dev/null | cut -f1; }

attempt=0
while true; do
    attempt=$((attempt + 1))
    echo "=== attempt $attempt at $(date -Is)  (revision $REVISION, xet disabled, 8 workers) ===" >> "$LOG"

    hf download "$REPO" --revision "$REVISION" --local-dir "$DEST" --max-workers 8 >> "$LOG" 2>&1 &
    child=$!

    # ── watchdog: kill the child if model/ stops growing ──────────────────
    last=$(size_of); stalled=0
    while kill -0 "$child" 2>/dev/null; do
        sleep "$POLL"
        now=$(size_of)
        if [ "${now:-0}" -gt "${last:-0}" ]; then
            stalled=0
            last=$now
        else
            stalled=$((stalled + POLL))
            if [ "$stalled" -ge "$STALL_LIMIT" ]; then
                echo "=== WATCHDOG: no growth for ${stalled}s, killing pid $child at $(date -Is) ===" >> "$LOG"
                kill -9 "$child" 2>/dev/null
                pkill -9 -P "$child" 2>/dev/null
                break
            fi
        fi
    done

    wait "$child" 2>/dev/null
    rc=$?

    # ── success requires rc=0 AND all 83 shards AND the index present ─────
    n=$(ls "$DEST"/model-*.safetensors 2>/dev/null | wc -l)
    if [ "$rc" -eq 0 ] && [ "$n" -eq 83 ] && [ -f "$DEST/model.safetensors.index.json" ]; then
        echo "=== download COMPLETE at $(date -Is): $n/83 shards, $(du -sh "$DEST" | cut -f1) ===" >> "$LOG"
        break
    fi

    echo "=== attempt $attempt ended rc=$rc, $n/83 shards, $(du -sh "$DEST" 2>/dev/null | cut -f1); retry in 20s ===" >> "$LOG"
    sleep 20
done
