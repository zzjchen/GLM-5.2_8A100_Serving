#!/usr/bin/env bash

# Validate the sparse-MLA integration on one visible A100 without loading the
# 474 GB checkpoint. This script is scheduler-neutral.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}
PYTHON_BIN=${PYTHON_BIN:-python}

usage() {
    cat <<'EOF'
Usage: bash scripts/test_kernels.sh [options]

Run on a host where at least one A100 GPU is already visible.

Options:
  --project-root PATH   Repository root (default: inferred from script)
  --python PATH         Python executable (default: python)
  -h, --help            Show this help

Environment setup:
  CONDA_SH and CONDA_ENV optionally activate the validated environment.
  CUDA_HOME, GCC_ROOT, MPFR_ROOT, GMP_ROOT, and MPC_ROOT optionally add the
  compiler and runtime paths needed by Triton JIT.
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --project-root)
            [[ $# -ge 2 ]] || { echo "error: --project-root requires a value" >&2; exit 2; }
            ROOT=$2
            shift 2
            ;;
        --python)
            [[ $# -ge 2 ]] || { echo "error: --python requires a value" >&2; exit 2; }
            PYTHON_BIN=$2
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

ROOT=$(cd "$ROOT" && pwd)
# shellcheck source=scripts/runtime_env.sh
source "$SCRIPT_DIR/runtime_env.sh"
glm52_setup_runtime
glm52_require_commands "$PYTHON_BIN" nvidia-smi
glm52_require_gpu_count 1

PATCH_ROOT=$ROOT/patches/vllm-pr-38476/files
if [[ ! -d "$PATCH_ROOT/tests/kernels/attention" ]]; then
    echo "error: patch tests not found under: $PATCH_ROOT" >&2
    exit 2
fi

echo "host: $(hostname)   date: $(date -Is)"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv

echo "=== versions and A100 capability ==="
"$PYTHON_BIN" - <<'PY'
import torch
import triton
import vllm

assert torch.cuda.is_available(), "CUDA is unavailable"
capability = torch.cuda.get_device_capability(0)
name = torch.cuda.get_device_name(0)
assert capability == (8, 0), f"expected sm80 A100, got {name} with {capability}"
print("vllm   ", vllm.__version__)
print("torch  ", torch.__version__, "cuda", torch.version.cuda)
print("triton ", triton.__version__)
print("device ", name)
print("cap    ", capability)
PY

echo "=== DeepGEMM must be unsupported on sm80 ==="
"$PYTHON_BIN" - <<'PY'
from vllm.utils.deep_gemm import has_deep_gemm, is_deep_gemm_supported

print("has_deep_gemm:", has_deep_gemm())
supported = is_deep_gemm_supported()
print("is_deep_gemm_supported:", supported)
assert supported is False, "DeepGEMM must not be selected on A100"
PY

echo "=== TRITON_MLA_SPARSE registration ==="
"$PYTHON_BIN" - <<'PY'
from vllm.v1.attention.backends.registry import AttentionBackendEnum

names = [entry.name for entry in AttentionBackendEnum]
print([name for name in names if "SPARSE" in name or "MLA" in name])
assert "TRITON_MLA_SPARSE" in names
PY

echo "=== kernel imports ==="
"$PYTHON_BIN" - <<'PY'
from vllm.v1.attention.backends.mla.triton_mla_sparse import TritonMLASparseBackend
from vllm.v1.attention.ops.mqa_logits_triton import (
    fp8_mqa_logits_triton,
    fp8_paged_mqa_logits_triton,
)
from vllm.v1.attention.ops.triton_mla_sparse_kernel import (
    triton_mla_sparse_attention,
)

print("backend:", TritonMLASparseBackend.get_name())
print("kernel imports: OK")
PY

echo "=== ported upstream unit tests ==="
cd "$PATCH_ROOT"
"$PYTHON_BIN" -m pytest -q \
    tests/kernels/attention/test_mqa_logits_triton.py \
    tests/kernels/attention/test_triton_mla_sparse_kernel.py

echo "kernel validation finished: $(date -Is)"
