from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .config import benchmark_config, default_benchmarks, public_config, suite_config
from .io import atomic_write_json, atomic_write_jsonl, read_jsonl, sha256_file, stable_hash


HLE_SYSTEM_PROMPT = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your answer choice}\n"
    "Answer: {your chosen answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)

COMPETITION_SYSTEM_PROMPT = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your final answer}\n"
    "Exact Answer: {your succinct, final answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}."
)

GPQA_TEMPLATE = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{question}

A) {A}
B) {B}
C) {C}
D) {D}"""

MMLU_INSTRUCTION = (
    "The following are multiple choice questions (with answers) about {category}. "
    'Think step by step and then output the answer in the format of "The answer is (X)" at the end.\n\n'
)

CHOICE_LETTERS = "ABCDEFGHIJ"


def _seed(benchmark: str, example_id: str, repeat_index: int, global_seed: int) -> int:
    value = f"{global_seed}\0{benchmark}\0{example_id}\0{repeat_index}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big") & 0x7FFFFFFF


def _options(options: list[str]) -> str:
    return "Options are:\n" + "\n".join(
        f"({letter}): {option}" for letter, option in zip(CHOICE_LETTERS, options)
    )


def _load(path: Path, expected: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"normalized dataset not found: {path}. Run the dataset preparation stage first."
        )
    rows = list(read_jsonl(path))
    if expected is not None and len(rows) != expected:
        raise ValueError(f"dataset {path} has {len(rows)} rows; expected {expected}")
    return rows


def _mmlu_prefixes(validation: list[dict[str, Any]]) -> dict[str, str]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in validation:
        groups[row["category"]].append(row)
    prefixes: dict[str, str] = {}
    for category, rows in groups.items():
        if len(rows) != 5:
            raise ValueError(f"MMLU-Pro category {category!r} has {len(rows)} validation shots, not 5")
        blocks = []
        for row in rows:
            blocks.append(f"Q: {row['question']}\n{_options(row['options'])}\n\n{row['cot_content']}")
        prefixes[category] = MMLU_INSTRUCTION.format(category=category) + "\n\n".join(blocks) + "\n\n"
    return prefixes


def _base_examples(
    config: dict[str, Any], benchmark: str, limit: int | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_root = Path(config["data_root"])
    spec = benchmark_config(config, benchmark)
    expected = spec.get("expected_examples")
    path = data_root / spec["dataset"]
    rows = _load(path, expected)
    if spec.get("expected_max_examples") is not None and not (
        0 < len(rows) <= int(spec["expected_max_examples"])
    ):
        raise ValueError(
            f"dataset {path} has {len(rows)} rows; expected at most "
            f"{spec['expected_max_examples']}"
        )
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    auxiliary: dict[str, Any] = {"dataset_path": str(path), "dataset_sha256": sha256_file(path)}
    if benchmark == "mmlu_pro":
        validation_path = data_root / spec["validation_dataset"]
        validation = _load(validation_path, spec["expected_validation_examples"])
        auxiliary["mmlu_prefixes"] = _mmlu_prefixes(validation)
        auxiliary["validation_path"] = str(validation_path)
        auxiliary["validation_sha256"] = sha256_file(validation_path)
    return rows, auxiliary


def _prompt_and_reference(
    benchmark: str,
    row: dict[str, Any],
    repeat_index: int,
    permutation_rng: random.Random,
    auxiliary: dict[str, Any],
) -> tuple[list[dict[str, str]], Any, dict[str, Any]]:
    metadata: dict[str, Any] = {}
    if benchmark == "hle":
        messages = [
            {"role": "system", "content": HLE_SYSTEM_PROMPT},
            {"role": "user", "content": row["question"]},
        ]
        metadata = {
            key: row.get(key) for key in ("answer_type", "raw_subject", "category")
        }
        return messages, row["answer"], metadata
    if benchmark in {"aime_2026", "hmmt_feb_2026"}:
        messages = [
            {"role": "system", "content": COMPETITION_SYSTEM_PROMPT},
            {"role": "user", "content": row["problem"]},
        ]
        if benchmark == "hmmt_feb_2026":
            metadata["problem_type"] = row.get("problem_type", [])
        return messages, row["answer"], metadata
    if benchmark == "gpqa_diamond":
        choices = [row["correct_answer"], *row["incorrect_answers"]]
        permutation = permutation_rng.sample(range(4), 4)
        permuted = [choices[index] for index in permutation]
        correct = "ABCD"[permuted.index(row["correct_answer"])]
        prompt = GPQA_TEMPLATE.format(
            question=row["question"], **dict(zip("ABCD", permuted))
        )
        metadata = {
            "permutation": permutation,
            "domain": row.get("domain"),
            "subdomain": row.get("subdomain"),
        }
        return [{"role": "user", "content": prompt}], correct, metadata
    if benchmark == "mmlu_pro":
        category = row["category"]
        prefix = auxiliary["mmlu_prefixes"].get(category)
        if prefix is None:
            raise ValueError(f"no MMLU-Pro validation prefix for category {category!r}")
        prompt = prefix + f"Q: {row['question']}\n{_options(row['options'])}\n"
        metadata = {"category": category, "source": row.get("src")}
        return [{"role": "user", "content": prompt}], row["answer"], metadata
    if benchmark == "simpleqa_verified":
        metadata = {
            key: row.get(key)
            for key in ("topic", "answer_type", "multi_step", "requires_reasoning")
        }
        return [{"role": "user", "content": row["problem"]}], row["answer"], metadata
    raise ValueError(f"unsupported benchmark: {benchmark}")


def _tokenizer(model_config: dict[str, Any]):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_config["tokenizer_path"], trust_remote_code=True, local_files_only=True
    )


def _prompt_tokens(tokenizer: Any, messages: list[dict[str, str]], model: dict[str, Any]) -> int:
    tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=model["reasoning_effort"],
        enable_thinking=model["enable_thinking"],
    )
    if hasattr(tokens, "input_ids"):
        tokens = tokens.input_ids
    return len(tokens)


def build_manifest(
    config: dict[str, Any],
    benchmark: str,
    output: str | Path,
    *,
    limit: int | None = None,
    global_seed: int = 20260810,
    force: bool = False,
) -> dict[str, Any]:
    output = Path(output)
    if output.exists() and not force:
        raise FileExistsError(f"manifest already exists: {output}; pass --force to replace it")
    spec = benchmark_config(config, benchmark)
    examples, auxiliary = _base_examples(config, benchmark, limit)
    tokenizer = _tokenizer(config["model"])
    repeats = int(spec["repeats"])
    permutation_rng = random.Random(0)
    requests: list[dict[str, Any]] = []

    # This order matches simple-evals: the full example list is repeated, rather
    # than emitting all repetitions of one question next to one another.
    for repeat_index in range(repeats):
        for row in examples:
            example_id = str(row["example_id"])
            messages, reference, metadata = _prompt_and_reference(
                benchmark, row, repeat_index, permutation_rng, auxiliary
            )
            prompt_tokens = _prompt_tokens(tokenizer, messages, config["model"])
            available = (
                int(config["model"]["context_length"])
                - int(config["model"]["safety_margin_tokens"])
                - prompt_tokens
            )
            max_completion_tokens = min(int(spec["max_completion_tokens"]), available)
            if max_completion_tokens < int(spec["minimum_completion_tokens"]):
                raise ValueError(
                    f"{benchmark}/{example_id} leaves only {max_completion_tokens} completion tokens "
                    f"after a {prompt_tokens}-token prompt"
                )
            seed = _seed(benchmark, example_id, repeat_index, global_seed)
            request_id = f"{benchmark}:{example_id}:r{repeat_index:02d}"
            requests.append(
                {
                    "schema_version": 1,
                    "request_id": request_id,
                    "benchmark": benchmark,
                    "example_id": example_id,
                    "repeat_index": repeat_index,
                    "messages": messages,
                    "reference": reference,
                    "metadata": metadata,
                    "prompt_tokens_preflight": prompt_tokens,
                    "generation": {
                        "n": 1,
                        "temperature": float(spec["temperature"]),
                        "top_p": float(spec["top_p"]),
                        "frequency_penalty": 0.0,
                        "presence_penalty": 0.0,
                        "max_completion_tokens": max_completion_tokens,
                        "seed": seed,
                        "reasoning_effort": config["model"]["reasoning_effort"],
                        "enable_thinking": bool(config["model"]["enable_thinking"]),
                        "stream": True,
                    },
                }
            )

    count = atomic_write_jsonl(output, requests)
    metadata = {
        "schema_version": 1,
        "benchmark": benchmark,
        "metric": spec["metric"],
        "scorer": spec["scorer"],
        "examples": len(examples),
        "repeats": repeats,
        "requests": count,
        "global_seed": global_seed,
        "dataset": {key: value for key, value in auxiliary.items() if key != "mmlu_prefixes"},
        "config": public_config(config),
        "manifest_sha256": sha256_file(output),
        "request_set_hash": stable_hash([row["request_id"] for row in requests]),
    }
    atomic_write_json(output.with_suffix(output.suffix + ".meta.json"), metadata)
    return metadata


def reuse_manifests(
    config: dict[str, Any],
    source_run_dir: str | Path,
    run_dir: str | Path,
    *,
    benchmarks: list[str] | None = None,
) -> dict[str, Any]:
    """Copy sealed request manifests into a distinct matched-control run."""
    source_run_dir = Path(source_run_dir).resolve()
    run_dir = Path(run_dir).resolve()
    names = list(benchmarks or default_benchmarks(config))
    if not names:
        raise RuntimeError("manifest reuse requires at least one benchmark")
    if len(names) != len(set(names)):
        raise RuntimeError("manifest reuse benchmark list contains duplicates")
    unknown = [name for name in names if name not in config["benchmarks"]]
    if unknown:
        raise RuntimeError(f"unknown manifest reuse benchmarks: {', '.join(unknown)}")

    results: dict[str, Any] = {}
    suite = suite_config(config)
    control_routing_protocol = None
    control_routing_protocol_hash = None
    if suite["role"] == "control":
        from .sampler import generation_routing_protocol

        control_routing_protocol = generation_routing_protocol(config["model"])
        if control_routing_protocol is None:
            raise RuntimeError("control manifest reuse requires a routing protocol")
        control_routing_protocol_hash = stable_hash(control_routing_protocol)
    for name in names:
        source_manifest = source_run_dir / name / "manifest.jsonl"
        source_metadata_path = source_manifest.with_suffix(".jsonl.meta.json")
        if not source_manifest.is_file() or not source_metadata_path.is_file():
            raise RuntimeError(f"missing sealed source manifest for {name}")
        source_sha256 = sha256_file(source_manifest)
        source_metadata_sha256 = sha256_file(source_metadata_path)
        try:
            source_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid source manifest metadata: {source_metadata_path}") from exc
        if (
            source_metadata.get("benchmark") != name
            or source_metadata.get("manifest_sha256") != source_sha256
        ):
            raise RuntimeError(f"source manifest seal is invalid for {name}")

        request_ids: set[str] = set()
        count = 0
        spec = benchmark_config(config, name)
        for row in read_jsonl(source_manifest):
            request_id = row.get("request_id")
            if row.get("benchmark") != name or not isinstance(request_id, str):
                raise RuntimeError(f"invalid source manifest identity for {name}")
            if request_id in request_ids:
                raise RuntimeError(f"duplicate source manifest request ID: {request_id}")
            request_ids.add(request_id)
            generation = row.get("generation") or {}
            if (
                generation.get("temperature") != float(spec["temperature"])
                or generation.get("top_p") != float(spec["top_p"])
                or int(generation.get("max_completion_tokens", -1))
                > int(spec["max_completion_tokens"])
                or generation.get("reasoning_effort")
                != config["model"]["reasoning_effort"]
                or generation.get("enable_thinking")
                is not bool(config["model"]["enable_thinking"])
            ):
                raise RuntimeError(
                    "source manifest generation protocol disagrees with control "
                    f"config: {name}"
                )
            count += 1
        if count != int(source_metadata.get("requests", -1)):
            raise RuntimeError(f"source manifest count seal is invalid for {name}")

        destination_manifest = run_dir / name / "manifest.jsonl"
        destination_metadata_path = destination_manifest.with_suffix(".jsonl.meta.json")
        destination_manifest.parent.mkdir(parents=True, exist_ok=True)
        if destination_manifest.exists():
            if sha256_file(destination_manifest) != source_sha256:
                raise RuntimeError(
                    f"destination manifest differs from sealed source for {name}"
                )
        else:
            shutil.copyfile(source_manifest, destination_manifest)
        destination_metadata = dict(source_metadata)
        destination_metadata["manifest_path"] = str(destination_manifest)
        destination_metadata["reused_from"] = {
            "manifest_path": str(source_manifest),
            "manifest_metadata_path": str(source_metadata_path),
            "manifest_sha256": source_sha256,
            "manifest_metadata_sha256": source_metadata_sha256,
        }
        destination_metadata["destination_suite"] = {
            "name": suite["name"],
            "role": suite["role"],
        }
        if control_routing_protocol is not None:
            destination_metadata["control_routing_protocol"] = (
                control_routing_protocol
            )
            destination_metadata["control_routing_protocol_hash"] = (
                control_routing_protocol_hash
            )
        atomic_write_json(destination_metadata_path, destination_metadata)
        results[name] = {
            "requests": count,
            "manifest_sha256": source_sha256,
            "source_manifest": str(source_manifest),
            "destination_manifest": str(destination_manifest),
        }
    return {
        "schema_version": 1,
        "source_run_dir": str(source_run_dir),
        "run_dir": str(run_dir),
        "benchmarks": names,
        "manifests": results,
    }
