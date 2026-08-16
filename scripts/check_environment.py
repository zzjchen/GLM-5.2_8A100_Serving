#!/usr/bin/env python3
"""Check the non-GPU invariants of the validated GLM-5.2 environment."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import sys
from pathlib import Path


EXPECTED = {
    "compressed-tensors": "0.17.0",
    "llguidance": "1.6.1",
    "torch": "2.11.0",
    "transformers": "5.12.1",
    "triton": "3.6.0",
    "vllm": "0.23.0",
    "xgrammar": "0.2.4",
}

PATCH_MARKERS = {
    "vllm/v1/attention/backends/registry.py": "TRITON_MLA_SPARSE",
    "vllm/platforms/cuda.py": "AttentionBackendEnum.TRITON_MLA_SPARSE",
    "vllm/v1/attention/backends/mla/indexer.py": "is_deep_gemm_supported()",
    "vllm/model_executor/layers/sparse_attn_indexer.py": (
        "fp8_paged_mqa_logits_triton("
    ),
}


def main() -> int:
    failures: list[str] = []

    if sys.version_info[:3] != (3, 11, 15):
        failures.append(f"Python is {sys.version.split()[0]}, expected 3.11.15")
    print(f"Python {sys.version.split()[0]}")

    for package, expected in EXPECTED.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            failures.append(f"missing package: {package}")
            continue
        print(f"{package} {actual}")
        if actual != expected:
            failures.append(f"{package} is {actual}, expected {expected}")

    vllm_root = Path(importlib.util.find_spec("vllm").submodule_search_locations[0])
    site_packages = vllm_root.parent
    for relative, marker in PATCH_MARKERS.items():
        target = site_packages / relative
        if not target.exists() or marker not in target.read_text():
            failures.append(f"missing patch marker {marker!r} in {relative}")
        else:
            print(f"patch marker OK: {relative}")

    if importlib.util.find_spec("flashinfer") is None:
        print("flashinfer absent (expected; sampler must be disabled at runtime)")
    else:
        print("flashinfer present (not required by the validated Triton path)")

    repo_root = Path(__file__).resolve().parents[1]
    model_path = repo_root / "model"
    if model_path.exists():
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        if config.model_type != "glm_moe_dsa":
            failures.append(
                f"model type is {config.model_type!r}, expected 'glm_moe_dsa'"
            )
        if "GlmMoeDsaForCausalLM" not in config.architectures:
            failures.append(f"unexpected architectures: {config.architectures}")
        print(f"model config {type(config).__name__}: {config.architectures}")
    else:
        print("model directory absent; skipped local AutoConfig check")

    if failures:
        print("\nENVIRONMENT CHECK FAILED", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1

    print("\nENVIRONMENT CHECK PASSED (non-GPU invariants)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
