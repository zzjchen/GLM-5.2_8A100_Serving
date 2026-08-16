#!/usr/bin/env bash
# Install the pinned runtime into the currently active Python environment.
# Create and activate the Conda environment before running this script.

set -euo pipefail

GLM52_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
GLM52_PIP_INDEX=${PIP_INDEX_URL:-https://pypi.org/simple}
GLM52_VLLM_WHEEL=vllm-0.23.0-2-cp38-abi3-manylinux_2_28_x86_64.whl
GLM52_VLLM_SHA256=872aeb7c36a1ea942216af067ce870ffdf960804e829367e1b4eb36d4831c03c

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Usage: bash scripts/install_environment.sh

Install the validated Python package set, verified vLLM wheel, and A100 patch
into the currently active Python environment.

Environment overrides:
  PYTHON_BIN      Python executable from the target environment (default: python)
  PIP_INDEX_URL   Python package index (default: https://pypi.org/simple)
EOF
    exit 0
fi
if [[ $# -ne 0 ]]; then
    echo "error: unexpected argument: $1 (use --help)" >&2
    exit 2
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "error: Python not found; activate glm52-sm80 first" >&2
    exit 2
fi

"$PYTHON_BIN" - <<'PY'
import sys

expected = (3, 11, 15)
if sys.version_info[:3] != expected:
    raise SystemExit(
        f"expected Python {'.'.join(map(str, expected))}, got {sys.version.split()[0]}"
    )
print(f"installing into Python {sys.version.split()[0]} at {sys.prefix}")
PY

"$PYTHON_BIN" -m pip install \
    --index-url "$GLM52_PIP_INDEX" \
    --no-deps \
    --requirement "$GLM52_ROOT/environment/pip-linux-x86_64.lock"

GLM52_WHEEL_DIR=$(mktemp -d /tmp/glm52-vllm-wheel.XXXXXX)
"$PYTHON_BIN" -m pip download \
    --index-url "$GLM52_PIP_INDEX" \
    --no-deps \
    --dest "$GLM52_WHEEL_DIR" \
    vllm==0.23.0
printf '%s  %s\n' \
    "$GLM52_VLLM_SHA256" \
    "$GLM52_WHEEL_DIR/$GLM52_VLLM_WHEEL" \
    | sha256sum --check --strict
"$PYTHON_BIN" -m pip install \
    --no-deps "$GLM52_WHEEL_DIR/$GLM52_VLLM_WHEEL"

"$PYTHON_BIN" "$GLM52_ROOT/scripts/apply_patch.py"
"$PYTHON_BIN" "$GLM52_ROOT/scripts/check_environment.py"

echo "environment installation complete"
echo "verified vLLM wheel retained at: $GLM52_WHEEL_DIR/$GLM52_VLLM_WHEEL"
echo "next GPU-only verification: bash scripts/test_kernels.sh"
