from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import atomic_write_json, read_jsonl, read_last_by_id, sha256_file
from .scoring import _extract_exact_answer, _math_answers_equivalent
from .sampler import generation_is_complete, utc_now


def validate_pilot(
    manifest_path: str | Path,
    generations_path: str | Path,
    output_path: str | Path,
    *,
    requests: int = 30,
    max_truncations: int = 1,
) -> dict[str, Any]:
    """Validate service health and context safety for a manifest prefix.

    Exact-answer agreement is diagnostic only. It is deliberately excluded
    from the pass criterion so protocol selection cannot cherry-pick quality.
    """
    if requests <= 0:
        raise ValueError("requests must be positive")
    if max_truncations < 0:
        raise ValueError("max_truncations cannot be negative")

    manifest_path = Path(manifest_path)
    generations_path = Path(generations_path)
    prefix: list[dict[str, Any]] = []
    for index, row in enumerate(read_jsonl(manifest_path)):
        if index >= requests:
            break
        prefix.append(row)
    if len(prefix) != requests:
        raise ValueError(
            f"pilot requested {requests} rows but manifest has only {len(prefix)}"
        )

    latest = read_last_by_id(generations_path)
    missing = 0
    errors = 0
    successful: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for request in prefix:
        generation = latest.get(request["request_id"])
        if generation is None:
            missing += 1
        elif not generation_is_complete(generation):
            errors += 1
        else:
            successful.append((request, generation))

    truncated = sum(bool(generation.get("truncated")) for _, generation in successful)
    cap_hits = sum(
        generation.get("finish_reason") == "length"
        or int(generation.get("tokens", {}).get("completion", 0))
        >= int(request["generation"]["max_completion_tokens"])
        for request, generation in successful
    )
    unclosed = sum(
        generation.get("reasoning_closed") is False for _, generation in successful
    )
    completion_tokens = [
        int(generation.get("tokens", {}).get("completion", 0))
        for _, generation in successful
    ]

    exact_eligible = 0
    exact_correct = 0
    for request, generation in successful:
        if generation.get("truncated"):
            continue
        exact_eligible += 1
        extracted = _extract_exact_answer(generation.get("visible_output") or "")
        exact_correct += _math_answers_equivalent(
            extracted, str(request["reference"])
        )

    passed = (
        missing == 0
        and errors == 0
        and truncated <= max_truncations
        and unclosed <= max_truncations
        and cap_hits <= max_truncations
    )
    result = {
        "schema_version": 1,
        "validated_at": utc_now(),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "generations_path": str(generations_path.resolve()),
        "generations_sha256": sha256_file(generations_path),
        "requests": requests,
        "successful": len(successful),
        "missing": missing,
        "errors": errors,
        "truncated": truncated,
        "completion_cap_hits": cap_hits,
        "unclosed_reasoning": unclosed,
        "max_allowed_each_context_failure": max_truncations,
        "completion_tokens": {
            "total": sum(completion_tokens),
            "mean": sum(completion_tokens) / len(completion_tokens)
            if completion_tokens
            else None,
            "max": max(completion_tokens) if completion_tokens else None,
        },
        "diagnostic_exact_answer": {
            "eligible_nontruncated": exact_eligible,
            "correct": exact_correct,
            "accuracy": exact_correct / exact_eligible if exact_eligible else None,
            "accuracy_all_requests_truncation_is_incorrect": exact_correct / requests,
            "truncated_scored_incorrect": True,
            "used_for_gate": False,
        },
        "passed": passed,
    }
    atomic_write_json(output_path, result)
    return result
