from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Iterator

from .io import atomic_write_json, atomic_write_jsonl, sha256_file


DATASETS: dict[str, dict[str, Any]] = {
    "aime_2026": {
        "repo_id": "MathArena/aime_2026",
        "revision": "d2de22f3c656b4f56cf8981212186377d1e23bc3",
        "source": "data/train-00000-of-00001.parquet",
        "source_sha256": "d91db799651b4cc1f0734f52792a695c9cc60dac342524b3d8e5b2ff31c3e957",
        "expected": 30,
    },
    "hmmt_feb_2026": {
        "repo_id": "MathArena/hmmt_feb_2026",
        "revision": "02fba4f74d8e68e73e66a02d540fd979c05c274c",
        "source": "data/train-00000-of-00001.parquet",
        "source_sha256": "e5fcff6b1c2262841c0c37bf6d7b42529f284528d5f0d5c45c52e8bf0654a916",
        "expected": 33,
    },
    "mmlu_pro": {
        "repo_id": "TIGER-Lab/MMLU-Pro",
        "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "sources": {
            "validation": "data/validation-00000-of-00001.parquet",
            "test": "data/test-00000-of-00001.parquet",
        },
        "source_sha256": {
            "validation": "139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078",
            "test": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
        },
        "expected": {"validation": 70, "test": 12032},
    },
    "simpleqa_verified": {
        "repo_id": "google/simpleqa-verified",
        "revision": "0dc97e0d28d8233463e005cdc4475cc2a13ba2dc",
        "source": "simpleqa_verified.csv",
        "source_sha256": "b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5",
        "expected": 1000,
    },
    "gpqa_diamond": {
        "url": "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv",
        "source": "gpqa_diamond.csv",
        "source_sha256": "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
        "upstream_commit": "652c89d0ca9df547706735883097e9537d40dc47",
        "expected": 198,
    },
    "hle": {
        "repo_id": "cais/hle",
        "revision": "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29",
        "source": "data/test-00000-of-00001.parquet",
        "source_sha256": "6d0ee0602e8aea6b159509577e884f48ecac7b8e3f6822a35f51335a446c726a",
        "expected_max": 2500,
        "gated": True,
    },
}

CORE_DATASETS = ("aime_2026", "hmmt_feb_2026", "gpqa_diamond", "hle")


DATASET_README = """# GLM-5.2 evaluation datasets

This directory contains immutable source snapshots and normalized JSONL files for
the GLM-5.2 32k evaluation. `MANIFEST.json` records source revisions, checksums,
row counts, and normalized-file checksums.

Do not publish or redistribute HLE. It is auto-gated by its authors and must only
be downloaded after accepting the terms at https://huggingface.co/datasets/cais/hle.

Recreate normalized files from the serving repository with:

    PYTHONPATH=. python -m evaluation.glm52_eval.data prepare --root THIS_DIRECTORY
"""


def _verify(path: Path, expected_sha256: str | None) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"checksum mismatch for {path}: expected {expected_sha256}, got {actual}")
    return actual


def _selected_datasets(benchmarks: Iterable[str] | None) -> list[str]:
    selected = list(benchmarks or CORE_DATASETS)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("dataset benchmark selection must be non-empty and unique")
    unknown = [name for name in selected if name not in DATASETS]
    if unknown:
        raise ValueError(f"unknown datasets: {', '.join(unknown)}")
    return selected


def download(
    root: Path, include_hle: bool, benchmarks: Iterable[str] | None = None
) -> None:
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    for name in _selected_datasets(benchmarks):
        spec = DATASETS[name]
        target = root / name
        target.mkdir(parents=True, exist_ok=True)
        if name == "gpqa_diamond":
            output = target / spec["source"]
            if not output.exists() or sha256_file(output) != spec["source_sha256"]:
                temporary = output.with_suffix(output.suffix + ".download")
                urllib.request.urlretrieve(spec["url"], temporary)
                _verify(temporary, spec["source_sha256"])
                os.replace(temporary, output)
            continue
        if name == "hle" and not include_hle:
            continue
        try:
            snapshot_download(
                repo_id=spec["repo_id"],
                repo_type="dataset",
                revision=spec["revision"],
                local_dir=target,
            )
        except Exception as exc:
            if name == "hle":
                raise RuntimeError(
                    "HLE is gated. Accept its Hugging Face terms and run `hf auth login`, "
                    "then repeat with --include-hle."
                ) from exc
            raise


def _duckdb_rows(path: Path, columns: list[str], where: str = "") -> Iterator[dict[str, Any]]:
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "dataset preparation requires duckdb==1.4.3; install evaluation/requirements-prepare.txt"
        ) from exc
    quoted = str(path).replace("'", "''")
    query = f"SELECT {', '.join(columns)} FROM read_parquet('{quoted}') {where}"
    connection = duckdb.connect()
    cursor = connection.execute(query)
    names = [item[0] for item in cursor.description]
    try:
        while True:
            batch = cursor.fetchmany(1000)
            if not batch:
                break
            for row in batch:
                yield dict(zip(names, row))
    finally:
        connection.close()


def _csv_rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def _normalize_aime(root: Path) -> tuple[Path, int]:
    spec = DATASETS["aime_2026"]
    source = root / "aime_2026" / spec["source"]
    _verify(source, spec["source_sha256"])
    rows = (
        {
            "example_id": str(row["problem_idx"]),
            "problem": row["problem"],
            "answer": str(row["answer"]),
        }
        for row in _duckdb_rows(source, ["problem_idx", "problem", "answer"])
    )
    output = root / "aime_2026" / "normalized.jsonl"
    count = atomic_write_jsonl(output, rows)
    if count != spec["expected"]:
        raise ValueError(f"AIME row count {count} != {spec['expected']}")
    return output, count


def _normalize_hmmt(root: Path) -> tuple[Path, int]:
    spec = DATASETS["hmmt_feb_2026"]
    source = root / "hmmt_feb_2026" / spec["source"]
    _verify(source, spec["source_sha256"])
    rows = (
        {
            "example_id": str(row["problem_idx"]),
            "problem": row["problem"],
            "answer": row["answer"],
            "problem_type": row["problem_type"],
        }
        for row in _duckdb_rows(source, ["problem_idx", "problem", "answer", "problem_type"])
    )
    output = root / "hmmt_feb_2026" / "normalized.jsonl"
    count = atomic_write_jsonl(output, rows)
    if count != spec["expected"]:
        raise ValueError(f"HMMT row count {count} != {spec['expected']}")
    return output, count


def _normalize_mmlu(root: Path) -> list[tuple[Path, int]]:
    spec = DATASETS["mmlu_pro"]
    outputs: list[tuple[Path, int]] = []
    columns = [
        "question_id",
        "question",
        "options",
        "answer",
        "answer_index",
        "cot_content",
        "category",
        "src",
    ]
    for split in ("validation", "test"):
        source = root / "mmlu_pro" / spec["sources"][split]
        _verify(source, spec["source_sha256"][split])
        rows = (
            {"example_id": str(row.pop("question_id")), **row}
            for row in _duckdb_rows(source, columns)
        )
        output = root / "mmlu_pro" / f"{split}.normalized.jsonl"
        count = atomic_write_jsonl(output, rows)
        if count != spec["expected"][split]:
            raise ValueError(f"MMLU-Pro {split} row count {count} != {spec['expected'][split]}")
        outputs.append((output, count))
    return outputs


def _normalize_simpleqa(root: Path) -> tuple[Path, int]:
    spec = DATASETS["simpleqa_verified"]
    source = root / "simpleqa_verified" / spec["source"]
    _verify(source, spec["source_sha256"])
    rows = (
        {
            "example_id": row["original_index"],
            "problem": row["problem"],
            "answer": row["answer"],
            "topic": row["topic"],
            "answer_type": row["answer_type"],
            "multi_step": row["multi_step"].lower() == "true",
            "requires_reasoning": row["requires_reasoning"].lower() == "true",
            "urls": row["urls"],
        }
        for row in _csv_rows(source)
    )
    output = root / "simpleqa_verified" / "normalized.jsonl"
    count = atomic_write_jsonl(output, rows)
    if count != spec["expected"]:
        raise ValueError(f"SimpleQA Verified row count {count} != {spec['expected']}")
    return output, count


def _normalize_gpqa(root: Path) -> tuple[Path, int]:
    spec = DATASETS["gpqa_diamond"]
    source = root / "gpqa_diamond" / spec["source"]
    _verify(source, spec["source_sha256"])
    rows = (
        {
            "example_id": row["Record ID"],
            "question": row["Question"],
            "correct_answer": row["Correct Answer"],
            "incorrect_answers": [row[f"Incorrect Answer {index}"] for index in range(1, 4)],
            "subdomain": row["Subdomain"],
            "domain": row["High-level domain"],
        }
        for row in _csv_rows(source)
    )
    output = root / "gpqa_diamond" / "normalized.jsonl"
    count = atomic_write_jsonl(output, rows)
    if count != spec["expected"]:
        raise ValueError(f"GPQA-Diamond row count {count} != {spec['expected']}")
    return output, count


def _normalize_hle(root: Path) -> tuple[Path, int] | None:
    spec = DATASETS["hle"]
    source = root / "hle" / spec["source"]
    if not source.exists():
        return None
    _verify(source, spec["source_sha256"])
    rows = _duckdb_rows(
        source,
        ["id", "question", "answer", "answer_type", "raw_subject", "category"],
        "WHERE image IS NULL OR image = ''",
    )
    normalized = (
        {
            "example_id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "answer_type": row["answer_type"],
            "raw_subject": row["raw_subject"],
            "category": row["category"],
        }
        for row in rows
    )
    output = root / "hle" / "normalized.jsonl"
    count = atomic_write_jsonl(output, normalized)
    if not 0 < count <= spec["expected_max"]:
        raise ValueError(f"unexpected HLE text-only row count: {count}")
    return output, count


def prepare(
    root: Path, benchmarks: Iterable[str] | None = None
) -> dict[str, Any]:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    selected = _selected_datasets(benchmarks)
    outputs: list[tuple[Path, int]] = []
    normalizers = {
        "aime_2026": lambda: [_normalize_aime(root)],
        "hmmt_feb_2026": lambda: [_normalize_hmmt(root)],
        "gpqa_diamond": lambda: [_normalize_gpqa(root)],
        "mmlu_pro": lambda: _normalize_mmlu(root),
        "simpleqa_verified": lambda: [_normalize_simpleqa(root)],
    }
    for name in selected:
        if name != "hle":
            outputs.extend(normalizers[name]())
    hle = _normalize_hle(root) if "hle" in selected else None
    if hle is not None:
        outputs.append(hle)

    normalized = {
        str(path.relative_to(root)): {
            "rows": count,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path, count in outputs
    }
    manifest = {
        "schema_version": 1,
        "selected_benchmarks": selected,
        "sources": {name: DATASETS[name] for name in selected},
        "normalized": normalized,
        "hle_status": (
            "ready"
            if hle
            else "missing_gated_source"
            if "hle" in selected
            else "not_selected"
        ),
    }
    atomic_write_json(root / "MANIFEST.json", manifest)
    (root / "README.md").write_text(DATASET_README, encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download or normalize pinned evaluation datasets")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("download", "prepare"):
        child = subparsers.add_parser(command)
        child.add_argument("--root", type=Path, required=True)
        child.add_argument("--benchmarks", nargs="+", choices=sorted(DATASETS))
        if command == "download":
            child.add_argument("--include-hle", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "download":
        download(args.root, args.include_hle, args.benchmarks)
        return 0
    manifest = prepare(args.root, args.benchmarks)
    print(json.dumps(manifest["normalized"], indent=2, sort_keys=True))
    if manifest["hle_status"] == "missing_gated_source":
        print("HLE source is not present; its adapter is installed but its manifest cannot be built.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
