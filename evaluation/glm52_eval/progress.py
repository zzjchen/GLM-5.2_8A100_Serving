from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io import read_jsonl
from .sampler import generation_is_complete, utc_now
from .scoring import (
    _extract_choice,
    _extract_exact_answer,
    _math_answers_equivalent,
)


def _read_newline_terminated_jsonl(path: Path):
    """Read the durable JSONL prefix while an append may be in progress.

    The generation writer appends one potentially large JSON object followed
    by LF. A concurrent reader can observe the final object before that LF (or
    before all of its bytes); that object is in flight, not a corrupt record.
    Completed newline-terminated records still fail loudly if malformed.
    """
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.endswith(b"\n"):
                break
            try:
                yield json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid JSONL record at {path}:{line_number}") from exc


def _percentile(values: list[int], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _local_correct(
    request: dict[str, Any], generation: dict[str, Any], scorer: str
) -> bool | None:
    # Only these scorers have a faithful local diagnostic. In particular,
    # HLE and SimpleQA cap hits are fixed-incorrect for final scoring, but a
    # collection of cap hits alone must not make progress reporting invent an
    # "exact_choice" metric for those judge-scored benchmarks.
    if scorer not in {"reasoning_judge", "exact_choice"}:
        return None
    if not generation_is_complete(generation):
        return None
    if generation.get("truncated") or not (generation.get("visible_output") or "").strip():
        return False
    visible = generation.get("visible_output") or ""
    if scorer == "reasoning_judge":
        extracted = _extract_exact_answer(visible)
        return _math_answers_equivalent(extracted, str(request["reference"]))
    if scorer == "exact_choice":
        return _extract_choice(visible, request["benchmark"]) == request["reference"]
    return None


def build_progress(
    benchmark_config: dict[str, Any],
    manifest_path: str | Path,
    generations_path: str | Path,
) -> dict[str, Any]:
    """Build a live, request-ID-based snapshot for an append-only generation.

    Completion order is intentionally ignored: long requests from an earlier
    repeat may finish after short requests from a later repeat.
    """
    manifest_path = Path(manifest_path)
    generations_path = Path(generations_path)
    requests = list(read_jsonl(manifest_path))
    request_by_id = {request["request_id"]: request for request in requests}
    if len(request_by_id) != len(requests):
        raise ValueError("manifest contains duplicate request IDs")

    latest: dict[str, dict[str, Any]] = {}
    artifact_lines = 0
    unknown_generation_ids: set[str] = set()
    if generations_path.exists():
        for generation in _read_newline_terminated_jsonl(generations_path):
            artifact_lines += 1
            request_id = generation.get("request_id")
            if not isinstance(request_id, str):
                continue
            if request_id not in request_by_id:
                unknown_generation_ids.add(request_id)
                continue
            # Exclude potentially huge reasoning/raw outputs so this remains
            # safe for multi-thousand-request live campaigns.
            compact = {
                key: generation.get(key)
                for key in (
                    "request_id",
                    "status",
                    "visible_output",
                    "truncated",
                    "reasoning_closed",
                    "tokens",
                )
            }
            if "finish_reason" in generation:
                compact["finish_reason"] = generation.get("finish_reason")
            latest[request_id] = compact

    by_repeat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for request in requests:
        by_repeat[int(request["repeat_index"])].append(request)

    scorer = str(benchmark_config["scorer"])

    def summarize(selected: list[dict[str, Any]]) -> dict[str, Any]:
        generated = [
            (request, latest[request["request_id"]])
            for request in selected
            if request["request_id"] in latest
        ]
        successful = [pair for pair in generated if generation_is_complete(pair[1])]
        errors = [pair for pair in generated if not generation_is_complete(pair[1])]
        completion_tokens = [
            int(generation.get("tokens", {}).get("completion", 0))
            for _, generation in successful
        ]
        local_scores = [
            _local_correct(request, generation, scorer)
            for request, generation in successful
        ]
        score_available = any(score is not None for score in local_scores)
        local_correct = sum(score is True for score in local_scores)
        cap_hits = sum(
            generation.get("finish_reason") == "length"
            or int(generation.get("tokens", {}).get("completion", 0))
            >= int(request["generation"]["max_completion_tokens"])
            for request, generation in successful
        )
        return {
            "requests": len(selected),
            "generated_latest": len(generated),
            "successful": len(successful),
            "errors": len(errors),
            "missing": len(selected) - len(generated),
            "pending_or_retryable": len(selected) - len(successful),
            "finish_reason_counts": dict(
                sorted(Counter(str(generation.get("finish_reason")) for _, generation in successful).items())
            ),
            "truncated": sum(bool(generation.get("truncated")) for _, generation in successful),
            "completion_cap_hits": cap_hits,
            "unclosed_reasoning": sum(
                generation.get("reasoning_closed") is False
                for _, generation in successful
            ),
            "local_diagnostic": (
                {
                    "scorer": "local_math_equivalence"
                    if scorer == "reasoning_judge"
                    else "exact_choice",
                    "correct": local_correct,
                    "accuracy_completed_successful": local_correct / len(successful)
                    if successful
                    else None,
                    "truncation_is_incorrect": True,
                    "not_primary_when_external_judge_configured": scorer
                    == "reasoning_judge",
                }
                if score_available
                else None
            ),
            "completion_tokens": {
                "total": sum(completion_tokens),
                "mean": statistics.mean(completion_tokens)
                if completion_tokens
                else None,
                "p50": _percentile(completion_tokens, 50),
                "p95": _percentile(completion_tokens, 95),
                "max": max(completion_tokens) if completion_tokens else None,
            },
        }

    repeats = {
        str(repeat): summarize(selected)
        for repeat, selected in sorted(by_repeat.items())
    }
    overall = summarize(requests)
    overall["complete"] = overall["successful"] == overall["requests"] and overall["errors"] == 0
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "benchmark": benchmark_config["name"],
        "manifest_path": str(manifest_path.resolve()),
        "generations_path": str(generations_path.resolve()),
        "artifact_lines": artifact_lines,
        "unique_known_generation_ids": len(latest),
        "duplicate_or_retry_lines": artifact_lines - len(latest) - len(unknown_generation_ids),
        "unknown_generation_ids": sorted(unknown_generation_ids),
        "overall": overall,
        "repeats": repeats,
    }
