from __future__ import annotations

import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

import numpy as np

from .io import atomic_write_json, read_jsonl, sha256_file, stable_hash
from .sampler import (
    generation_is_complete,
    generation_routing_protocol,
    scoreable_generation_view,
    validate_generation_routing_metadata,
)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), percentile))


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _cluster_bootstrap(
    groups: dict[str, list[bool]], samples: int = 10000, seed: int = 20260810
) -> tuple[float, float]:
    means = np.asarray([np.mean(values) for values in groups.values()], dtype=float)
    if not len(means):
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(samples, dtype=float)
    for index in range(samples):
        bootstrap[index] = np.mean(rng.choice(means, size=len(means), replace=True))
    low, high = np.percentile(bootstrap, [2.5, 97.5])
    return float(low), float(high)


def _calibration_rms(confidences: list[float], outcomes: list[bool], bin_size: int = 100) -> float | None:
    if not confidences:
        return None
    order = np.argsort(np.asarray(confidences))
    confidence = np.asarray(confidences, dtype=float)[order]
    correct = np.asarray(outcomes, dtype=float)[order]
    squared = 0.0
    for start in range(0, len(confidence), bin_size):
        end = min(start + bin_size, len(confidence))
        weight = (end - start) / len(confidence)
        squared += weight * float((np.mean(confidence[start:end]) - np.mean(correct[start:end])) ** 2)
    return math.sqrt(squared)


def _latest_scores(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        result[row["request_id"]] = {
            key: row.get(key)
            for key in (
                "request_id",
                "example_id",
                "repeat_index",
                "status",
                "score",
                "grade",
                "confidence",
                "rule_score",
                "extracted_answer",
            )
        }
    return result


def _judge_metrics(path: Path, request_ids: set[str]) -> dict[str, Any] | None:
    latest: dict[str, dict[str, Any]] = {}
    accounting_records: list[dict[str, Any]] = []
    failed_score_rows = 0
    legacy_unattributed_attempts = 0
    for row in read_jsonl(path):
        if row["request_id"] in request_ids:
            latest[row["request_id"]] = row
            if isinstance(row.get("judge"), dict):
                accounting_records.append(row["judge"])
            elif isinstance(row.get("judge_failure"), dict):
                accounting_records.append(row["judge_failure"])
            elif row.get("status") == "judge_error":
                # Before failure accounting was added, an exhausted two-pass
                # parser retry retained neither response usage nor attempts.
                # Its error type proves that both API calls returned content
                # and failed in the parser, but their token/cost records cannot
                # be reconstructed from the legacy row.
                if row.get("error_type") in {"JSONDecodeError", "ValueError"}:
                    legacy_unattributed_attempts += 2
            if row.get("status") == "judge_error":
                failed_score_rows += 1
    judged = [
        row["judge"]
        for row in latest.values()
        if isinstance(row.get("judge"), dict)
    ]
    if not accounting_records and not legacy_unattributed_attempts:
        return None
    models = sorted(
        {
            str(row.get("model"))
            for row in accounting_records
            if row.get("model") is not None
        }
    )
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    attempts = legacy_unattributed_attempts
    usage_unavailable_api_attempts = legacy_unattributed_attempts
    reported_cost_usd = 0.0
    cost_reported_responses = 0
    for row in accounting_records:
        usage = row.get("usage") or {}
        row_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        row_completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        prompt_tokens += row_prompt_tokens
        completion_tokens += row_completion_tokens
        total_tokens += int(
            usage.get("total_tokens")
            if usage.get("total_tokens") is not None
            else row_prompt_tokens + row_completion_tokens
        )
        attempts += int(row.get("attempts", 0) or 0)
        usage_unavailable_api_attempts += int(
            row.get("usage_unavailable_api_attempts", 0) or 0
        )
        if usage.get("cost") is not None:
            reported_cost_usd += float(usage["cost"])
            cost_reported_responses += 1
    return {
        "models": models,
        "judged_responses": len(judged),
        "api_attempts": attempts,
        "failed_score_rows": failed_score_rows,
        "usage_unavailable_api_attempts": usage_unavailable_api_attempts,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reported_cost_usd": reported_cost_usd,
        "cost_reported_responses": cost_reported_responses,
        "reported_cost_is_lower_bound": usage_unavailable_api_attempts > 0,
    }


def _generation_metrics(
    path: Path, sample_ids: set[str]
) -> tuple[
    dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]
]:
    latest: dict[str, dict[str, Any]] = {}
    samples: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        request_id = row["request_id"]
        visible, effective_truncated, recovered_from_raw = scoreable_generation_view(row)
        tokens = dict(row.get("tokens", {}))
        reasoning_closed = row.get("reasoning_closed")
        reasoning_output = row.get("reasoning_output", "")
        if recovered_from_raw:
            tokens["visible_estimate"] = int(tokens.get("reasoning_estimate", 0))
            tokens["reasoning_estimate"] = 0
            reasoning_closed = True
            reasoning_output = ""
        compact = {
            "status": row.get("status"),
            "truncated": effective_truncated,
            "reasoning_closed": reasoning_closed,
            "tokens": tokens,
            "usage": row.get("usage", {}),
            "timing": row.get("timing", {}),
            "max_completion_tokens": (row.get("generation") or {}).get(
                "max_completion_tokens"
            ),
            "started_epoch": row.get("started_epoch"),
            "ended_epoch": row.get("ended_epoch"),
            "run_id": row.get("run_id", "legacy"),
            "configured_concurrency": row.get("configured_concurrency"),
        }
        if "finish_reason" in row:
            compact["finish_reason"] = row.get("finish_reason")
        latest[request_id] = compact
        if request_id in sample_ids:
            samples[request_id] = {
                "visible_output": visible,
                "reasoning_output": reasoning_output,
                "finish_reason": row.get("finish_reason"),
                "truncated": effective_truncated,
                "response_recovered_from_raw": recovered_from_raw,
            }
    successful = [row for row in latest.values() if generation_is_complete(row)]
    starts = [float(row["started_epoch"]) for row in successful if row.get("started_epoch")]
    ends = [float(row["ended_epoch"]) for row in successful if row.get("ended_epoch")]
    completion_tokens = sum(int(row["tokens"].get("completion", 0)) for row in successful)
    prompt_tokens = sum(int(row["tokens"].get("prompt", 0)) for row in successful)
    reasoning_tokens = sum(
        int(row["tokens"].get("reasoning_estimate", 0)) for row in successful
    )
    visible_tokens = sum(int(row["tokens"].get("visible_estimate", 0)) for row in successful)
    generation_costs = [
        float(row["usage"]["cost"])
        for row in successful
        if isinstance(row.get("usage"), dict) and row["usage"].get("cost") is not None
    ]
    completion_tokens_per_request = [
        int(row["tokens"].get("completion", 0)) for row in successful
    ]
    reasoning_tokens_per_request = [
        int(row["tokens"].get("reasoning_estimate", 0)) for row in successful
    ]
    visible_tokens_per_request = [
        int(row["tokens"].get("visible_estimate", 0)) for row in successful
    ]
    request_latencies = [
        float(row["timing"]["total_seconds"])
        for row in successful
        if row["timing"].get("total_seconds") is not None
    ]
    finish_reasons = Counter(str(row.get("finish_reason")) for row in successful)
    completion_cap_hits = sum(
        row.get("finish_reason") == "length"
        or (
            row.get("max_completion_tokens") is not None
            and int(row["tokens"].get("completion", 0))
            >= int(row["max_completion_tokens"])
        )
        for row in successful
    )
    run_times: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"starts": [], "ends": []})
    for row in successful:
        if row.get("started_epoch") and row.get("ended_epoch"):
            run_times[str(row["run_id"])]["starts"].append(float(row["started_epoch"]))
            run_times[str(row["run_id"])]["ends"].append(float(row["ended_epoch"]))
    run_spans = {
        run_id: max(times["ends"]) - min(times["starts"])
        for run_id, times in run_times.items()
        if times["starts"] and times["ends"]
    }
    span = sum(run_spans.values()) if run_spans else None
    ttfts = [
        float(row["timing"]["ttft_seconds"])
        for row in successful
        if row["timing"].get("ttft_seconds") is not None
    ]
    wall_rates = [
        float(row["timing"]["wall_output_tokens_per_second"])
        for row in successful
        if row["timing"].get("wall_output_tokens_per_second") is not None
    ]
    stream_rates = [
        float(row["timing"]["stream_decode_tokens_per_second"])
        for row in successful
        if row["timing"].get("stream_decode_tokens_per_second") is not None
    ]
    inter_token_latencies = [
        float(row["timing"]["mean_inter_token_latency_seconds"])
        for row in successful
        if row["timing"].get("mean_inter_token_latency_seconds") is not None
    ]
    result = {
        "requests": len(latest),
        "successful_requests": len(successful),
        "failed_requests": len(latest) - len(successful),
        "truncated_requests": sum(bool(row.get("truncated")) for row in successful),
        "finish_reason_counts": dict(sorted(finish_reasons.items())),
        "length_finished_requests": int(finish_reasons.get("length", 0)),
        "completion_cap_hit_requests": completion_cap_hits,
        "unclosed_reasoning_requests": sum(
            row.get("reasoning_closed") is False for row in successful
        ),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens_estimate": reasoning_tokens,
        "visible_tokens_estimate": visible_tokens,
        "reported_generation_cost_usd": sum(generation_costs),
        "generation_cost_reported_responses": len(generation_costs),
        "generation_cost_is_lower_bound": bool(generation_costs)
        and len(generation_costs) != len(successful),
        "completion_tokens_per_request_p50": _percentile(
            completion_tokens_per_request, 50
        ),
        "completion_tokens_per_request_p95": _percentile(
            completion_tokens_per_request, 95
        ),
        "completion_tokens_per_request_max": (
            max(completion_tokens_per_request) if completion_tokens_per_request else None
        ),
        "reasoning_tokens_per_request_p50": _percentile(
            reasoning_tokens_per_request, 50
        ),
        "reasoning_tokens_per_request_p95": _percentile(
            reasoning_tokens_per_request, 95
        ),
        "visible_tokens_per_request_p50": _percentile(
            visible_tokens_per_request, 50
        ),
        "visible_tokens_per_request_p95": _percentile(
            visible_tokens_per_request, 95
        ),
        "request_latency_seconds_p50": _percentile(request_latencies, 50),
        "request_latency_seconds_p95": _percentile(request_latencies, 95),
        "observed_active_run_seconds": span,
        "run_spans_seconds": run_spans,
        "configured_concurrency_values": sorted(
            {
                int(row["configured_concurrency"])
                for row in successful
                if row.get("configured_concurrency") is not None
            }
        ),
        "wall_output_tokens_per_second": (
            completion_tokens / span if span is not None and span > 0 else None
        ),
        "total_tokens_per_second": (
            (prompt_tokens + completion_tokens) / span if span is not None and span > 0 else None
        ),
        "request_wall_output_tokens_per_second_p50": median(wall_rates) if wall_rates else None,
        "request_wall_output_tokens_per_second_mean": mean(wall_rates) if wall_rates else None,
        "request_wall_output_tokens_per_second_p95": _percentile(wall_rates, 95),
        "request_stream_decode_tokens_per_second_p50": median(stream_rates) if stream_rates else None,
        "request_stream_decode_tokens_per_second_mean": mean(stream_rates) if stream_rates else None,
        "request_stream_decode_tokens_per_second_p95": _percentile(stream_rates, 95),
        "mean_inter_token_latency_seconds_p50": _percentile(inter_token_latencies, 50),
        "mean_inter_token_latency_seconds_p95": _percentile(inter_token_latencies, 95),
        "ttft_seconds_p50": _percentile(ttfts, 50),
        "ttft_seconds_p95": _percentile(ttfts, 95),
    }
    return result, samples, latest


def _quality_metrics(
    benchmark: str,
    spec: dict[str, Any],
    requests: list[dict[str, Any]],
    scores: dict[str, dict[str, Any]],
    generations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    request_ids = {request["request_id"] for request in requests}
    missing = [request["request_id"] for request in requests if request["request_id"] not in scores]
    failed = [
        row
        for request_id, row in scores.items()
        if request_id in request_ids and row["status"] != "ok"
    ]
    if missing or failed:
        raise RuntimeError(
            f"cannot aggregate an incomplete run: {len(missing)} missing scores, "
            f"{len(failed)} scoring/generation failures"
        )
    ordered = [scores[request["request_id"]] for request in requests]
    outcomes = [bool(row["score"]) for row in ordered]
    successes = sum(outcomes)
    count = len(outcomes)
    score = successes / count
    groups: dict[str, list[bool]] = defaultdict(list)
    for row in ordered:
        groups[str(row["example_id"])].append(bool(row["score"]))

    if spec["metric"] == "mean_at_10":
        repeats = {len(values) for values in groups.values()}
        if repeats != {10}:
            raise RuntimeError(f"mean@10 requires exactly 10 scores per example, got {sorted(repeats)}")
        ci_low, ci_high = _cluster_bootstrap(groups)
        majority = mean(sum(values) > len(values) / 2 for values in groups.values())
        pass_at_10 = mean(any(values) for values in groups.values())
        extras = {"majority_at_10": majority, "pass_at_10": pass_at_10}
    else:
        ci_low, ci_high = _wilson(successes, count)
        extras = {}

    result: dict[str, Any] = {
        "metric": spec["metric"],
        "score": score,
        "correct": successes,
        "scored_responses": count,
        "examples": len(groups),
        "confidence_interval_95": [ci_low, ci_high],
        **extras,
    }
    cap_outcomes: list[bool] = []
    non_cap_outcomes: list[bool] = []
    for row in ordered:
        generation = generations.get(str(row["request_id"]))
        if generation is None or not generation_is_complete(generation):
            raise RuntimeError(
                f"cannot stratify quality without a complete generation: "
                f"{row['request_id']}"
            )
        completion_tokens = int((generation.get("tokens") or {}).get("completion", 0))
        max_completion_tokens = generation.get("max_completion_tokens")
        cap_hit = generation.get("finish_reason") == "length" or (
            max_completion_tokens is not None
            and completion_tokens >= int(max_completion_tokens)
        )
        (cap_outcomes if cap_hit else non_cap_outcomes).append(bool(row["score"]))

    def stratum(values: list[bool]) -> dict[str, Any]:
        correct = sum(values)
        return {
            "responses": len(values),
            "correct": correct,
            "accuracy": correct / len(values) if values else None,
        }

    result["completion_cap_strata"] = {
        "cap_hit": stratum(cap_outcomes),
        "not_cap_hit": stratum(non_cap_outcomes),
    }
    if spec.get("official_reference_score") is not None:
        reference = float(spec["official_reference_score"])
        result["official_reference_score"] = reference
        result["absolute_delta_percentage_points"] = (score - reference) * 100
        result["relative_score_retention"] = score / reference if reference else None

    if benchmark == "simpleqa_verified":
        grades = [row.get("grade") for row in ordered]
        correct = grades.count("correct") / count
        incorrect = grades.count("incorrect") / count
        not_attempted = grades.count("not_attempted") / count
        attempted = correct + incorrect
        attempted_accuracy = correct / attempted if attempted else 0.0
        result["simpleqa"] = {
            "correct": correct,
            "incorrect": incorrect,
            "not_attempted": not_attempted,
            "attempted": attempted,
            "accuracy_given_attempted": attempted_accuracy,
            "f1": 2 * attempted_accuracy * correct / (attempted_accuracy + correct)
            if attempted_accuracy + correct
            else 0.0,
        }

    if benchmark == "hle":
        confidence_rows = [row for row in ordered if row.get("confidence") is not None]
        result["calibration"] = {
            "responses": len(confidence_rows),
            "rms_error_100_example_bins": _calibration_rms(
                [float(row["confidence"]) / 100 for row in confidence_rows],
                [bool(row["score"]) for row in confidence_rows],
            ),
        }

        metadata = {
            request["request_id"]: request.get("metadata", {}) for request in requests
        }
        for field, output_key in (
            ("category", "per_category"),
            ("answer_type", "per_answer_type"),
        ):
            groups_by_field: dict[str, list[bool]] = defaultdict(list)
            for row in ordered:
                value = metadata[row["request_id"]].get(field, "unknown")
                groups_by_field[str(value)].append(bool(row["score"]))
            result[output_key] = {
                key: {"accuracy": mean(values), "count": len(values)}
                for key, values in sorted(groups_by_field.items())
            }
        result["macro_category_accuracy"] = mean(
            value["accuracy"] for value in result["per_category"].values()
        )

    if benchmark in {"aime_2026", "hmmt_feb_2026"}:
        comparable = [row for row in ordered if row.get("rule_score") is not None]
        result["judge_rule_agreement"] = (
            mean(bool(row["score"]) == bool(row["rule_score"]) for row in comparable)
            if comparable
            else None
        )

    if benchmark == "mmlu_pro":
        categories: dict[str, list[bool]] = defaultdict(list)
        metadata = {request["request_id"]: request.get("metadata", {}) for request in requests}
        for row in ordered:
            category = metadata[row["request_id"]].get("category", "unknown")
            categories[category].append(bool(row["score"]))
        per_category = {
            key: {"accuracy": mean(values), "count": len(values)}
            for key, values in sorted(categories.items())
        }
        result["per_category"] = per_category
        result["macro_category_accuracy"] = mean(
            value["accuracy"] for value in per_category.values()
        )
    return result


def _html_report(
    benchmark: str,
    summary: dict[str, Any],
    sample_requests: list[dict[str, Any]],
    sample_generations: dict[str, dict[str, Any]],
    scores: dict[str, dict[str, Any]],
) -> str:
    rows = []
    for request in sample_requests:
        request_id = request["request_id"]
        generation = sample_generations.get(request_id, {})
        score = scores.get(request_id, {})
        prompt = "\n\n".join(
            f"[{message['role']}] {message['content']}" for message in request["messages"]
        )
        rows.append(
            "<section><h3>"
            + html.escape(request_id)
            + "</h3><h4>Prompt</h4><pre>"
            + html.escape(prompt)
            + "</pre><h4>Visible response</h4><pre>"
            + html.escape(generation.get("visible_output", ""))
            + "</pre><p>Reference: <code>"
            + html.escape(str(request["reference"]))
            + "</code>; extracted: <code>"
            + html.escape(str(score.get("extracted_answer")))
            + "</code>; score: "
            + html.escape(str(score.get("score")))
            + "</p></section>"
        )
    return """<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:2rem auto}}pre{{white-space:pre-wrap;background:#f5f5f5;padding:1rem}}section{{border-top:1px solid #bbb}}</style>
</head><body><h1>{title}</h1><h2>Summary</h2><pre>{summary}</pre>{rows}</body></html>
""".format(
        title=html.escape(f"{benchmark} evaluation"),
        summary=html.escape(json.dumps(summary, indent=2, sort_keys=True)),
        rows="".join(rows),
    )


def build_report(
    config: dict[str, Any],
    benchmark_spec: dict[str, Any],
    manifest_path: str | Path,
    generations_path: str | Path,
    scores_path: str | Path,
    output_dir: str | Path,
    *,
    audit_examples: int = 50,
) -> dict[str, Any]:
    benchmark = benchmark_spec["name"]
    manifest_path = Path(manifest_path)
    generations_path = Path(generations_path)
    scores_path = Path(scores_path)
    output_dir = Path(output_dir)
    manifest_sha256 = sha256_file(manifest_path)
    generation_sha256 = sha256_file(generations_path)
    score_sha256 = sha256_file(scores_path)
    requests = list(read_jsonl(manifest_path))
    manifest_metadata_path = manifest_path.with_suffix(
        manifest_path.suffix + ".meta.json"
    )
    if not manifest_metadata_path.is_file():
        raise RuntimeError(
            "manifest metadata is missing; refusing to build report: "
            f"{manifest_metadata_path}"
        )
    manifest_metadata = json.loads(
        manifest_metadata_path.read_text(encoding="utf-8")
    )
    if manifest_metadata.get("manifest_sha256") != manifest_sha256:
        raise RuntimeError("manifest metadata SHA-256 does not match manifest bytes")
    if manifest_metadata.get("benchmark") != benchmark:
        raise RuntimeError("manifest metadata benchmark does not match report benchmark")
    if int(manifest_metadata.get("requests", -1)) != len(requests):
        raise RuntimeError("manifest metadata request count does not match manifest")

    artifact_metadata: dict[Path, dict[str, Any]] = {}
    for artifact in (generations_path, scores_path):
        metadata_path = artifact.with_suffix(artifact.suffix + ".meta.json")
        if not metadata_path.is_file():
            raise RuntimeError(
                f"artifact metadata is missing; refusing to build report: {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("manifest_sha256") != manifest_sha256:
            raise RuntimeError(f"artifact metadata does not match manifest: {artifact}")
        if metadata.get("complete") is not True:
            raise RuntimeError(f"artifact is incomplete; refusing to build report: {artifact}")
        artifact_sha256 = (
            generation_sha256 if artifact == generations_path else score_sha256
        )
        if metadata.get("output_sha256") != artifact_sha256:
            raise RuntimeError(
                f"artifact metadata output SHA-256 does not match bytes: {artifact}"
            )
        artifact_metadata[artifact] = metadata
    if artifact_metadata[scores_path].get("generations_sha256") != generation_sha256:
        raise RuntimeError(
            "score artifact was produced from a different generation file; "
            "rerun scoring before reporting"
        )
    score_metadata = artifact_metadata[scores_path]
    generation_metadata = artifact_metadata[generations_path]
    generation_routing = validate_generation_routing_metadata(
        generations_path,
        generation_metadata,
        expected_protocol=generation_routing_protocol(config["model"]),
    )
    routing_protocol_hash = (
        generation_routing.get("sha256")
        if generation_routing is not None
        else None
    )
    manifest_routing_protocol = manifest_metadata.get("control_routing_protocol")
    manifest_routing_hash = manifest_metadata.get("control_routing_protocol_hash")
    if generation_routing is not None:
        if (
            manifest_routing_protocol != generation_routing.get("protocol")
            or manifest_routing_hash != routing_protocol_hash
            or stable_hash(manifest_routing_protocol) != manifest_routing_hash
        ):
            raise RuntimeError(
                "control manifest metadata does not preserve routing provenance"
            )
    elif manifest_routing_protocol is not None or manifest_routing_hash is not None:
        raise RuntimeError(
            "local generation cannot use control-routed manifest metadata"
        )
    if score_metadata.get("generation_routing_protocol_hash") != routing_protocol_hash:
        raise RuntimeError(
            "score metadata does not preserve generation-routing provenance"
        )
    if generation_routing is not None and score_metadata.get(
        "generation_routing_provenance"
    ) != generation_routing:
        raise RuntimeError(
            "score metadata routing provenance disagrees with generation metadata"
        )
    scoring_protocol = score_metadata.get("scoring_protocol")
    scoring_protocol_summary = None
    if scoring_protocol is not None:
        scoring_protocol_hash = score_metadata.get("scoring_protocol_hash")
        if not isinstance(scoring_protocol, dict) or not isinstance(
            scoring_protocol_hash, str
        ):
            raise RuntimeError("score metadata contains an invalid scoring protocol")
        if stable_hash(scoring_protocol) != scoring_protocol_hash:
            raise RuntimeError("score metadata scoring-protocol hash does not match")
        legacy_protocol_rows = 0
        for score_row in read_jsonl(scores_path):
            row_protocol_hash = score_row.get("scoring_protocol_hash")
            if row_protocol_hash is None:
                legacy_protocol_rows += 1
            elif row_protocol_hash != scoring_protocol_hash:
                raise RuntimeError(
                    "score rows contain a scoring-protocol hash mismatch"
                )
            if score_row.get("generation_routing_protocol_hash") != routing_protocol_hash:
                raise RuntimeError(
                    "score rows do not preserve generation-routing provenance"
                )
        recorded_legacy_rows = int(
            score_metadata.get("legacy_rows_without_scoring_protocol", 0)
        )
        if legacy_protocol_rows != recorded_legacy_rows:
            raise RuntimeError(
                "score metadata legacy protocol-row count does not match score bytes"
            )
        scoring_protocol_summary = {
            "protocol": scoring_protocol,
            "sha256": scoring_protocol_hash,
            "provenance": score_metadata.get("scoring_protocol_provenance"),
            "legacy_rows_without_fingerprint": legacy_protocol_rows,
        }
    prompt_tokens_preflight = [
        int(request["prompt_tokens_preflight"])
        for request in requests
        if request.get("prompt_tokens_preflight") is not None
    ]
    request_completion_ceilings = [
        int(request["generation"]["max_completion_tokens"])
        for request in requests
        if isinstance(request.get("generation"), dict)
        and request["generation"].get("max_completion_tokens") is not None
    ]

    def distribution(values: list[int]) -> dict[str, Any] | None:
        if not values:
            return None
        return {
            "min": min(values),
            "p50": _percentile(values, 50),
            "p95": _percentile(values, 95),
            "max": max(values),
        }

    sample_requests = requests[:audit_examples]
    sample_ids = {request["request_id"] for request in sample_requests}
    scores = _latest_scores(scores_path)
    performance, sample_generations, generations = _generation_metrics(
        generations_path, sample_ids
    )
    if generation_routing is not None:
        performance["generation_cost_is_lower_bound"] = (
            int(performance["generation_cost_reported_responses"])
            != int(performance["successful_requests"])
        )
    quality = _quality_metrics(
        benchmark, benchmark_spec, requests, scores, generations
    )
    summary = {
        "schema_version": 1,
        "benchmark": benchmark,
        "quality": quality,
        "performance": performance,
        "judge_usage": _judge_metrics(
            scores_path, {request["request_id"] for request in requests}
        ),
        "scoring_protocol": scoring_protocol_summary,
        "generation_routing_provenance": generation_routing,
        "artifacts": {
            "manifest": {"path": str(manifest_path.resolve()), "sha256": manifest_sha256},
            "manifest_metadata": {
                "path": str(manifest_metadata_path.resolve()),
                "sha256": sha256_file(manifest_metadata_path),
            },
            "generations": {
                "path": str(generations_path.resolve()),
                "sha256": generation_sha256,
            },
            "generations_metadata": {
                "path": str(
                    generations_path.with_suffix(
                        generations_path.suffix + ".meta.json"
                    ).resolve()
                ),
                "sha256": sha256_file(
                    generations_path.with_suffix(
                        generations_path.suffix + ".meta.json"
                    )
                ),
            },
            "scores": {"path": str(scores_path.resolve()), "sha256": score_sha256},
            "scores_metadata": {
                "path": str(
                    scores_path.with_suffix(scores_path.suffix + ".meta.json").resolve()
                ),
                "sha256": sha256_file(
                    scores_path.with_suffix(scores_path.suffix + ".meta.json")
                ),
            },
        },
        "protocol": {
            "context_length": config["model"]["context_length"],
            "safety_margin_tokens": config["model"]["safety_margin_tokens"],
            "reasoning_effort": config["model"]["reasoning_effort"],
            "enable_thinking": config["model"]["enable_thinking"],
            "temperature": benchmark_spec["temperature"],
            "top_p": benchmark_spec["top_p"],
            "configured_concurrency": benchmark_spec["concurrency"],
            "max_completion_tokens": benchmark_spec["max_completion_tokens"],
            "prompt_tokens_preflight": distribution(prompt_tokens_preflight),
            "request_max_completion_tokens": distribution(
                request_completion_ceilings
            ),
            "requests_below_configured_max_completion_tokens": sum(
                value < int(benchmark_spec["max_completion_tokens"])
                for value in request_completion_ceilings
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "summary.json", summary)
    (output_dir / "report.html").write_text(
        _html_report(benchmark, summary, sample_requests, sample_generations, scores),
        encoding="utf-8",
    )
    return summary
