#!/usr/bin/env bash

# Shared, scheduler-neutral runtime setup for the public Bash entry points.
# Source this file; do not execute it directly.

glm52_die() {
    echo "error: $*" >&2
    return 2
}

glm52_setup_runtime() {
    if [[ -n "${CONDA_SH:-}" ]]; then
        if [[ ! -f "$CONDA_SH" ]]; then
            glm52_die "CONDA_SH does not exist: $CONDA_SH" || return
        fi
        # shellcheck disable=SC1090
        source "$CONDA_SH"
    fi

    if [[ -n "${CONDA_ENV:-}" ]]; then
        if ! command -v conda >/dev/null 2>&1; then
            glm52_die "CONDA_ENV is set but conda is unavailable; set CONDA_SH" || return
        fi
        conda activate "$CONDA_ENV"
    fi

    if [[ -n "${CUDA_HOME:-}" ]]; then
        export PATH="$CUDA_HOME/bin:$PATH"
    fi
    if [[ -n "${GCC_ROOT:-}" ]]; then
        export PATH="$GCC_ROOT/bin:$PATH"
    fi

    local runtime_libraries=()
    [[ -n "${GCC_ROOT:-}" ]] && runtime_libraries+=("$GCC_ROOT/lib64")
    [[ -n "${MPFR_ROOT:-}" ]] && runtime_libraries+=("$MPFR_ROOT/lib")
    [[ -n "${GMP_ROOT:-}" ]] && runtime_libraries+=("$GMP_ROOT/lib")
    [[ -n "${MPC_ROOT:-}" ]] && runtime_libraries+=("$MPC_ROOT/lib")
    [[ -n "${CUDA_HOME:-}" ]] && runtime_libraries+=("$CUDA_HOME/lib64")
    if (( ${#runtime_libraries[@]} > 0 )); then
        local joined_libraries
        joined_libraries=$(IFS=:; echo "${runtime_libraries[*]}")
        export LD_LIBRARY_PATH="$joined_libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}

glm52_require_commands() {
    local command_name
    for command_name in "$@"; do
        if ! command -v "$command_name" >/dev/null 2>&1; then
            glm52_die "required command not found: $command_name" || return
        fi
    done
}

glm52_require_gpu_count() {
    local required=$1
    local python_bin=${PYTHON_BIN:-python}
    local visible
    visible=$("$python_bin" -c 'import torch; print(torch.cuda.device_count())') || return
    if (( visible < required )); then
        glm52_die "requires at least $required visible GPU(s), but PyTorch sees $visible" || return
    fi
    echo "visible GPUs: $visible"
}

glm52_validate_run_id() {
    local run_id=$1
    if [[ ! "$run_id" =~ ^[A-Za-z0-9._-]+$ ]]; then
        glm52_die "run ID may contain only letters, digits, dots, underscores, and hyphens" || return
    fi
}
