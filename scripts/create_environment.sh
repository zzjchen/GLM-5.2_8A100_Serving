#!/usr/bin/env bash
# Create a new environment matching the validated glm52-sm80 package state.
# This script refuses to overwrite an existing prefix and does not alter the
# validated environment. GPU verification is a separate on-GPU step.

set -euo pipefail

GLM52_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GLM52_CONDA=${GLM52_CONDA:-${CONDA_EXE:-conda}}
GLM52_TARGET_PREFIX=${1:-}

if [[ -z "$GLM52_TARGET_PREFIX" ]]; then
    echo "usage: bash scripts/create_environment.sh /absolute/new/conda/prefix" >&2
    exit 2
fi
if [[ "$GLM52_TARGET_PREFIX" != /* ]]; then
    echo "target prefix must be absolute: $GLM52_TARGET_PREFIX" >&2
    exit 2
fi
if [[ -e "$GLM52_TARGET_PREFIX" ]]; then
    echo "refusing to overwrite existing path: $GLM52_TARGET_PREFIX" >&2
    exit 2
fi
if ! command -v "$GLM52_CONDA" >/dev/null 2>&1; then
    echo "conda executable not found; set GLM52_CONDA=/absolute/path/to/conda" >&2
    exit 2
fi

"$GLM52_CONDA" create -y \
    --prefix "$GLM52_TARGET_PREFIX" \
    --file "$GLM52_ROOT/environment/conda-linux-64.public.lock"

GLM52_PYTHON="$GLM52_TARGET_PREFIX/bin/python"
PYTHON_BIN="$GLM52_PYTHON" \
    bash "$GLM52_ROOT/scripts/install_environment.sh"

echo "environment created at: $GLM52_TARGET_PREFIX"
echo "next GPU-only verification: bash scripts/test_kernels.sh"
