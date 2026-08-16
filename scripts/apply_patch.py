#!/usr/bin/env python3
"""
Port vLLM PR #38476 (TRITON_MLA_SPARSE backend for SM8x) onto an installed
vLLM 0.23.0 site-packages tree.

This is a PORT, not a straight `git apply`. The PR branch is main-as-of-May-2026
plus the feature; vLLM 0.23.0 shipped later and independently added
  * XPU branches (`torch.ops.vllm.xpu_fp8_mqa_logits`) around both call sites, and
  * a `RuntimeError` guard that hard-requires DeepGEMM on CUDA,
neither of which exists on the PR branch. Dropping the PR's files in wholesale
would silently delete XPU support, so the three edits to sparse_attn_indexer.py
are applied surgically as `if xpu / elif deep_gemm / else triton`.

The 3 new kernel/backend files carry no such conflict and are copied verbatim.

Every step is idempotent -- re-running is safe and reports "already applied".
"""

import argparse
import ast
import shutil
import sys
import sysconfig
from pathlib import Path

NEW_FILES = [
    "vllm/v1/attention/backends/mla/triton_mla_sparse.py",
    "vllm/v1/attention/ops/mqa_logits_triton.py",
    "vllm/v1/attention/ops/triton_mla_sparse_kernel.py",
]

INDEXER = "vllm/model_executor/layers/sparse_attn_indexer.py"
INDEXER_METADATA = "vllm/v1/attention/backends/mla/indexer.py"

# ── simple, unambiguous anchor rewrites ──────────────────────────────────────
# (file, anchor, replacement, marker-that-means-already-applied, description)
EDITS = [
    (
        "vllm/v1/attention/backends/registry.py",
        '    CUTLASS_MLA = "vllm.v1.attention.backends.mla.cutlass_mla.CutlassMLABackend"',
        '    TRITON_MLA_SPARSE = (\n'
        '        "vllm.v1.attention.backends.mla.triton_mla_sparse.TritonMLASparseBackend"\n'
        '    )\n'
        '    CUTLASS_MLA = "vllm.v1.attention.backends.mla.cutlass_mla.CutlassMLABackend"',
        "TRITON_MLA_SPARSE = (",
        "register TRITON_MLA_SPARSE in AttentionBackendEnum",
    ),
    (
        "vllm/platforms/cuda.py",
        "                AttentionBackendEnum.TRITON_MLA,\n"
        "                AttentionBackendEnum.FLASHMLA_SPARSE,",
        "                AttentionBackendEnum.TRITON_MLA,\n"
        "                AttentionBackendEnum.TRITON_MLA_SPARSE,\n"
        "                AttentionBackendEnum.FLASHMLA_SPARSE,",
        "AttentionBackendEnum.TRITON_MLA_SPARSE,",
        "add TRITON_MLA_SPARSE to the MLA backend priority list",
    ),
    # The attention metadata builder runs before the patched Triton logits
    # kernel. vLLM 0.23 gates DeepGEMM scheduling metadata with the import-only
    # check, which is true on sm80 even though the kernel cannot launch there.
    (
        INDEXER_METADATA,
        "from vllm.utils.deep_gemm import (\n"
        "    get_paged_mqa_logits_metadata,\n"
        "    has_deep_gemm,\n"
        ")",
        "from vllm.utils.deep_gemm import (\n"
        "    get_paged_mqa_logits_metadata,\n"
        "    is_deep_gemm_supported,\n"
        ")",
        "    is_deep_gemm_supported,\n)",
        "metadata builder: import the device-aware DeepGEMM capability check",
    ),
    (
        INDEXER_METADATA,
        "            if current_platform.is_cuda() and has_deep_gemm():",
        "            if current_platform.is_cuda() and is_deep_gemm_supported():",
        "current_platform.is_cuda() and is_deep_gemm_supported()",
        "metadata builder: skip DeepGEMM scheduling metadata on sm80",
    ),
    # ── sparse_attn_indexer.py: imports ──────────────────────────────────────
    (
        INDEXER,
        "from vllm.utils.deep_gemm import (\n"
        "    fp8_fp4_mqa_logits,\n"
        "    fp8_fp4_paged_mqa_logits,\n"
        "    has_deep_gemm,\n"
        ")",
        "from vllm.utils.deep_gemm import (\n"
        "    fp8_fp4_mqa_logits,\n"
        "    fp8_fp4_paged_mqa_logits,\n"
        "    has_deep_gemm,\n"
        "    is_deep_gemm_supported,\n"
        ")",
        "    is_deep_gemm_supported,\n)",
        "import is_deep_gemm_supported (device-aware, unlike has_deep_gemm)",
    ),
    (
        INDEXER,
        "from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton",
        "from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton\n"
        "from vllm.v1.attention.ops.mqa_logits_triton import (\n"
        "    fp8_mqa_logits_triton,\n"
        "    fp8_paged_mqa_logits_triton,\n"
        ")",
        "from vllm.v1.attention.ops.mqa_logits_triton import (",
        "import the Triton MQA-logits fallbacks",
    ),
    # ── sparse_attn_indexer.py: compute the gate once per call ───────────────
    (
        INDEXER,
        "    topk_indices_buffer[: hidden_states.shape[0]] = -1\n"
        "    if has_prefill:",
        "    topk_indices_buffer[: hidden_states.shape[0]] = -1\n"
        "    # DeepGEMM availability is constant per process; check once for both\n"
        "    # branches. On sm80 DeepGEMM imports fine but no kernel can launch, so\n"
        "    # this must be the capability check, not has_deep_gemm().\n"
        "    use_deep_gemm = is_deep_gemm_supported()\n"
        "    if not use_deep_gemm:\n"
        "        assert not use_fp4_cache, (\n"
        '            "Triton sparse-MLA fallback does not support FP4 KV cache"\n'
        "        )\n"
        "    if has_prefill:",
        "    use_deep_gemm = is_deep_gemm_supported()",
        "gate DeepGEMM on device capability once per forward",
    ),
    # ── sparse_attn_indexer.py: prefill call site ────────────────────────────
    (
        INDEXER,
        "            else:\n"
        "                logits = fp8_fp4_mqa_logits(\n"
        "                    (q_slice_cast, q_scale_slice),\n"
        "                    (k_quant_cast, k_scale_cast),\n"
        "                    weights[chunk.token_start : chunk.token_end],\n"
        "                    chunk.cu_seqlen_ks,\n"
        "                    chunk.cu_seqlen_ke,\n"
        "                    clean_logits=False,\n"
        "                )\n"
        "            num_rows = logits.shape[0]",
        "            elif use_deep_gemm:\n"
        "                logits = fp8_fp4_mqa_logits(\n"
        "                    (q_slice_cast, q_scale_slice),\n"
        "                    (k_quant_cast, k_scale_cast),\n"
        "                    weights[chunk.token_start : chunk.token_end],\n"
        "                    chunk.cu_seqlen_ks,\n"
        "                    chunk.cu_seqlen_ke,\n"
        "                    clean_logits=False,\n"
        "                )\n"
        "            else:\n"
        "                # SM80/SM121 Triton fallback (PR #38476).\n"
        "                logits = fp8_mqa_logits_triton(\n"
        "                    q_slice_cast,\n"
        "                    (k_quant_cast, k_scale_cast),\n"
        "                    weights[chunk.token_start : chunk.token_end],\n"
        "                    chunk.cu_seqlen_ks,\n"
        "                    chunk.cu_seqlen_ke,\n"
        "                    clean_logits=False,\n"
        "                )\n"
        "            num_rows = logits.shape[0]",
        "logits = fp8_mqa_logits_triton(",
        "prefill: route to Triton MQA logits when DeepGEMM is unusable",
    ),
    # ── sparse_attn_indexer.py: decode call site ─────────────────────────────
    (
        INDEXER,
        "        else:\n"
        "            logits = fp8_fp4_paged_mqa_logits(\n"
        "                (padded_q_quant_cast, padded_q_scale),\n"
        "                kv_cache,\n"
        "                weights[:num_padded_tokens],\n"
        "                seq_lens,\n"
        "                decode_metadata.block_table,\n"
        "                decode_metadata.schedule_metadata,\n"
        "                max_model_len=max_model_len,\n"
        "                clean_logits=False,\n"
        "            )\n"
        "        num_rows = logits.shape[0]",
        "        elif use_deep_gemm:\n"
        "            logits = fp8_fp4_paged_mqa_logits(\n"
        "                (padded_q_quant_cast, padded_q_scale),\n"
        "                kv_cache,\n"
        "                weights[:num_padded_tokens],\n"
        "                seq_lens,\n"
        "                decode_metadata.block_table,\n"
        "                decode_metadata.schedule_metadata,\n"
        "                max_model_len=max_model_len,\n"
        "                clean_logits=False,\n"
        "            )\n"
        "        else:\n"
        "            # SM80/SM121 Triton fallback (PR #38476). Downstream topk reads\n"
        "            # only up to `seq_lens`, so size the buffer to the active batch\n"
        "            # max rather than the configured model max.\n"
        "            active_max_model_len = attn_metadata_narrowed.max_seq_len\n"
        "            logits = fp8_paged_mqa_logits_triton(\n"
        "                padded_q_quant_cast,\n"
        "                kv_cache,\n"
        "                weights[:num_padded_tokens],\n"
        "                seq_lens,\n"
        "                decode_metadata.block_table,\n"
        "                max_model_len=active_max_model_len,\n"
        "                clean_logits=False,\n"
        "            )\n"
        "        num_rows = logits.shape[0]",
        "logits = fp8_paged_mqa_logits_triton(",
        "decode: route to Triton paged MQA logits when DeepGEMM is unusable",
    ),
    # ── sparse_attn_indexer.py: relax the hard DeepGEMM requirement ──────────
    # 0.23.0 raises at construction if DeepGEMM is absent. With the Triton
    # fallback present that is no longer a fatal condition on CUDA.
    (
        INDEXER,
        "        if current_platform.is_cuda() and not has_deep_gemm():\n"
        "            raise RuntimeError(\n"
        '                "Sparse Attention Indexer CUDA op requires DeepGEMM to be installed."\n'
        "            )",
        "        if current_platform.is_cuda() and not is_deep_gemm_supported():\n"
        "            # PR #38476: sm80/sm121 fall back to Triton kernels instead of\n"
        "            # hard-failing. Only warn so the path is visible in the log.\n"
        "            logger.warning_once(\n"
        '                "DeepGEMM unusable on this device (needs sm90+); '
        'sparse MLA indexer will use the Triton fallback."\n'
        "            )",
        "sparse MLA indexer will use the Triton fallback",
        "relax the hard DeepGEMM requirement to a warning",
    ),
]


def log(ok, msg):
    print(f"[{'OK  ' if ok else 'FAIL'}] {msg}")
    return ok


def backup(p: Path):
    b = Path(str(p) + ".orig")
    if not b.exists():
        shutil.copy2(p, b)


def apply_new_files(sp: Path, src: Path) -> bool:
    ok = True
    for rel in NEW_FILES:
        s, d = src / rel, sp / rel
        if not s.exists():
            ok = log(False, f"source missing: {rel}")
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists() and d.read_text() == s.read_text():
            log(True, f"already present: {rel}")
            continue
        if d.exists():
            backup(d)
        shutil.copy2(s, d)
        log(True, f"installed: {rel}")
    return ok


def apply_edits(sp: Path) -> bool:
    ok = True
    for rel, anchor, repl, marker, desc in EDITS:
        f = sp / rel
        if not f.exists():
            ok = log(False, f"{rel} not found")
            continue
        text = f.read_text()
        if marker in text:
            log(True, f"already applied: {desc}")
            continue
        if anchor not in text:
            ok = log(False, f"ANCHOR NOT FOUND in {rel}: {desc}")
            continue
        backup(f)
        f.write_text(text.replace(anchor, repl, 1))
        log(True, f"applied: {desc}")
    return ok


def verify(sp: Path) -> bool:
    print("\n=== verification ===")
    ok = True
    targets = NEW_FILES + sorted({e[0] for e in EDITS})
    for rel in targets:
        f = sp / rel
        try:
            ast.parse(f.read_text())
            log(True, f"parses: {rel}")
        except Exception as e:
            ok = log(False, f"SYNTAX ERROR in {rel}: {e}")

    # every marker must now be present
    for rel, _anchor, _repl, marker, desc in EDITS:
        if marker not in (sp / rel).read_text():
            ok = log(False, f"marker missing after patch: {desc}")
    return ok


def main():
    repository_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(
        description="Apply the GLM-5.2 sm80 integration to the active Python environment"
    )
    ap.add_argument(
        "--site-packages",
        default=sysconfig.get_paths()["purelib"],
        help="target site-packages directory (default: active Python environment)",
    )
    ap.add_argument(
        "--pr-files",
        default=repository_root / "patches" / "vllm-pr-38476" / "files",
        help="ported upstream files (default: this repository's pinned copy)",
    )
    args = ap.parse_args()

    sp, src = Path(args.site_packages), Path(args.pr_files)
    print(f"site-packages: {sp}\npr files:      {src}\n")

    results = [apply_new_files(sp, src), apply_edits(sp), verify(sp)]
    if all(results):
        print("\nPATCH APPLIED SUCCESSFULLY")
        return 0
    print("\nPATCH INCOMPLETE -- see FAIL lines above")
    return 1


if __name__ == "__main__":
    sys.exit(main())
