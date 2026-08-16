from __future__ import annotations

import html
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import default_benchmarks, suite_config
from .io import atomic_write_json, sha256_file, stable_hash


PUBLISHER_REFERENCE_PROTOCOL: dict[str, Any] = {
    "source_url": "https://z.ai/blog/glm-5.2",
    "sampling": {"temperature": 1.0, "top_p": 0.95},
    "maximum_generation_tokens": 163840,
    "hle_default_subset": "text-only",
    "hle_full_set_marker": "*",
    "aime_hmmt_judge": "GPT-5.5 (medium)",
    "comparison_scope": (
        "Publisher headline references; not a protocol-matched quantization ablation."
    ),
}


def _verify_benchmark_summary(
    run_dir: Path, benchmark: str
) -> tuple[dict[str, Any], Path]:
    path = run_dir / benchmark / "report" / "summary.json"
    if not path.is_file():
        raise RuntimeError(f"missing benchmark report: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("schema_version") != 1 or summary.get("benchmark") != benchmark:
        raise RuntimeError(f"invalid benchmark report identity: {path}")
    if not isinstance(summary.get("quality"), dict) or not isinstance(
        summary.get("performance"), dict
    ):
        raise RuntimeError(f"benchmark report lacks quality/performance data: {path}")
    artifacts = summary.get("artifacts")
    required_artifacts = {
        "manifest": run_dir / benchmark / "manifest.jsonl",
        "manifest_metadata": run_dir / benchmark / "manifest.jsonl.meta.json",
        "generations": run_dir / benchmark / "generations.jsonl",
        "generations_metadata": run_dir
        / benchmark
        / "generations.jsonl.meta.json",
        "scores": run_dir / benchmark / "scores.jsonl",
        "scores_metadata": run_dir / benchmark / "scores.jsonl.meta.json",
    }
    if not isinstance(artifacts, dict) or not set(required_artifacts) <= set(artifacts):
        missing = sorted(set(required_artifacts) - set(artifacts or {}))
        raise RuntimeError(
            f"benchmark report lacks required artifact records: {path}; "
            f"missing {', '.join(missing)}"
        )
    for name, expected_path in required_artifacts.items():
        artifact = artifacts[name]
        if not isinstance(artifact, dict):
            raise RuntimeError(f"invalid {benchmark} {name} artifact record: {path}")
        artifact_path = Path(str(artifact.get("path", ""))).resolve()
        if artifact_path != expected_path.resolve():
            raise RuntimeError(
                f"wrong {benchmark} {name} artifact path: {artifact_path}; "
                f"expected {expected_path.resolve()}"
            )
        expected = artifact.get("sha256")
        if not artifact_path.is_file():
            raise RuntimeError(f"missing {benchmark} {name} artifact: {artifact_path}")
        actual = sha256_file(artifact_path)
        if actual != expected:
            raise RuntimeError(
                f"stale {benchmark} report: {name} checksum is {actual}, expected {expected}"
            )

    artifact_metadata: dict[str, dict[str, Any]] = {}
    for name in ("manifest_metadata", "generations_metadata", "scores_metadata"):
        metadata_path = required_artifacts[name]
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"invalid {benchmark} {name} completeness metadata: {metadata_path}"
            ) from exc
        if not isinstance(metadata, dict):
            raise RuntimeError(
                f"invalid {benchmark} {name} completeness metadata: {metadata_path}"
            )
        artifact_metadata[name] = metadata

    manifest_metadata = artifact_metadata["manifest_metadata"]
    generation_metadata = artifact_metadata["generations_metadata"]
    score_metadata = artifact_metadata["scores_metadata"]
    manifest_sha256 = str(artifacts["manifest"]["sha256"])
    generations_sha256 = str(artifacts["generations"]["sha256"])
    scores_sha256 = str(artifacts["scores"]["sha256"])

    request_count = manifest_metadata.get("requests")
    if not isinstance(request_count, int) or isinstance(request_count, bool) or request_count < 1:
        raise RuntimeError(
            f"invalid {benchmark} manifest request count: {request_count!r}"
        )
    if manifest_metadata.get("manifest_sha256") != manifest_sha256:
        raise RuntimeError(
            f"{benchmark} manifest metadata does not seal the accepted manifest"
        )

    if (
        generation_metadata.get("complete") is not True
        or generation_metadata.get("scope_complete") is not True
    ):
        raise RuntimeError(
            f"{benchmark} generation metadata is not complete for the full manifest"
        )
    generation_expectations = {
        "manifest_sha256": manifest_sha256,
        "output_sha256": generations_sha256,
        "requests_in_manifest": request_count,
        "successful_total": request_count,
        "errors_total": 0,
    }
    for field, expected_value in generation_expectations.items():
        if generation_metadata.get(field) != expected_value:
            raise RuntimeError(
                f"{benchmark} generation metadata {field} is "
                f"{generation_metadata.get(field)!r}, expected {expected_value!r}"
            )

    if score_metadata.get("complete") is not True:
        raise RuntimeError(
            f"{benchmark} score metadata is not complete for the full manifest"
        )
    score_expectations = {
        "manifest_sha256": manifest_sha256,
        "generations_sha256": generations_sha256,
        "output_sha256": scores_sha256,
        "requests_in_manifest": request_count,
        "successful_total": request_count,
        "errors_total": 0,
    }
    for field, expected_value in score_expectations.items():
        if score_metadata.get(field) != expected_value:
            raise RuntimeError(
                f"{benchmark} score metadata {field} is "
                f"{score_metadata.get(field)!r}, expected {expected_value!r}"
            )

    quality = summary["quality"]
    performance = summary["performance"]
    report_expectations = {
        "quality.scored_responses": quality.get("scored_responses"),
        "performance.requests": performance.get("requests"),
        "performance.successful_requests": performance.get("successful_requests"),
    }
    for field, actual_value in report_expectations.items():
        if actual_value != request_count:
            raise RuntimeError(
                f"{benchmark} report {field} is {actual_value!r}, "
                f"expected {request_count!r}"
            )
    if performance.get("failed_requests") != 0:
        raise RuntimeError(
            f"{benchmark} report contains failed requests: "
            f"{performance.get('failed_requests')!r}"
        )

    scoring_protocol = summary.get("scoring_protocol")
    if not isinstance(scoring_protocol, dict):
        raise RuntimeError(f"benchmark report lacks scoring-protocol seal: {path}")
    sealed_protocol = scoring_protocol.get("protocol")
    protocol_hash = scoring_protocol.get("sha256")
    if not isinstance(sealed_protocol, dict) or not isinstance(protocol_hash, str):
        raise RuntimeError(f"invalid benchmark scoring-protocol seal: {path}")
    if stable_hash(sealed_protocol) != protocol_hash:
        raise RuntimeError(f"benchmark scoring-protocol hash mismatch: {path}")
    if (
        score_metadata.get("scoring_protocol_hash") != protocol_hash
        or score_metadata.get("scoring_protocol") != sealed_protocol
    ):
        raise RuntimeError(
            f"benchmark scoring protocol disagrees with score metadata: {path}"
        )
    return summary, path


def _quality_row(summary: dict[str, Any]) -> dict[str, Any]:
    quality = summary["quality"]
    keep = (
        "metric",
        "score",
        "correct",
        "scored_responses",
        "examples",
        "confidence_interval_95",
        "majority_at_10",
        "pass_at_10",
        "official_reference_score",
        "absolute_delta_percentage_points",
        "relative_score_retention",
        "macro_category_accuracy",
        "judge_rule_agreement",
        "simpleqa",
        "calibration",
        "per_category",
        "per_answer_type",
        "completion_cap_strata",
    )
    return {key: quality[key] for key in keep if key in quality}


def _performance_row(summary: dict[str, Any]) -> dict[str, Any]:
    performance = summary["performance"]
    keep = (
        "requests",
        "successful_requests",
        "failed_requests",
        "truncated_requests",
        "finish_reason_counts",
        "length_finished_requests",
        "completion_cap_hit_requests",
        "unclosed_reasoning_requests",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens_estimate",
        "visible_tokens_estimate",
        "completion_tokens_per_request_p50",
        "completion_tokens_per_request_p95",
        "completion_tokens_per_request_max",
        "reasoning_tokens_per_request_p50",
        "reasoning_tokens_per_request_p95",
        "visible_tokens_per_request_p50",
        "visible_tokens_per_request_p95",
        "request_latency_seconds_p50",
        "request_latency_seconds_p95",
        "observed_active_run_seconds",
        "configured_concurrency_values",
        "wall_output_tokens_per_second",
        "total_tokens_per_second",
        "request_stream_decode_tokens_per_second_p50",
        "request_stream_decode_tokens_per_second_p95",
        "ttft_seconds_p50",
        "ttft_seconds_p95",
        "reported_generation_cost_usd",
        "generation_cost_reported_responses",
        "generation_cost_is_lower_bound",
    )
    row = {key: performance.get(key) for key in keep}
    successful = int(row.get("successful_requests") or 0)
    for count_key, rate_key in (
        ("truncated_requests", "truncated_rate"),
        ("completion_cap_hit_requests", "completion_cap_hit_rate"),
        ("unclosed_reasoning_requests", "unclosed_reasoning_rate"),
    ):
        row[rate_key] = (
            int(row.get(count_key) or 0) / successful if successful else None
        )
    return row


def _reference_protocol_comparisons(
    config: dict[str, Any],
    protocol: dict[str, dict[str, Any]],
    benchmark_names: Iterable[str],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    reasoning_judge = (config.get("judges") or {}).get("reasoning") or {}
    for benchmark in benchmark_names:
        spec = (config.get("benchmarks") or {}).get(benchmark) or {}
        scorer = spec.get("scorer")
        if scorer in {"hle_judge", "reasoning_judge"}:
            local_scorer = reasoning_judge.get("model")
        else:
            local_scorer = scorer
        local_protocol = protocol.get(benchmark) or {}
        local_temperature = local_protocol.get("temperature")
        local_top_p = local_protocol.get("top_p")
        local_ceiling = local_protocol.get("max_completion_tokens")
        publisher_judge = (
            PUBLISHER_REFERENCE_PROTOCOL["aime_hmmt_judge"]
            if benchmark in {"aime_2026", "hmmt_feb_2026"}
            else None
        )
        row: dict[str, Any] = {
            "publisher_temperature": PUBLISHER_REFERENCE_PROTOCOL["sampling"][
                "temperature"
            ],
            "deployment_temperature": local_temperature,
            "temperature_match": local_temperature
            == PUBLISHER_REFERENCE_PROTOCOL["sampling"]["temperature"],
            "publisher_top_p": PUBLISHER_REFERENCE_PROTOCOL["sampling"]["top_p"],
            "deployment_top_p": local_top_p,
            "top_p_match": local_top_p
            == PUBLISHER_REFERENCE_PROTOCOL["sampling"]["top_p"],
            "publisher_maximum_generation_tokens": PUBLISHER_REFERENCE_PROTOCOL[
                "maximum_generation_tokens"
            ],
            "deployment_maximum_completion_tokens": local_ceiling,
            "completion_ceiling_match": local_ceiling
            == PUBLISHER_REFERENCE_PROTOCOL["maximum_generation_tokens"],
            "publisher_scorer_or_judge": publisher_judge,
            "deployment_scorer_or_judge": local_scorer,
            "scorer_comparison": (
                "publisher_not_specified"
                if publisher_judge is None
                else "match"
                if str(local_scorer).lower() == str(publisher_judge).lower()
                else "different"
            ),
        }
        if benchmark == "hle":
            row.update(
                {
                    "publisher_subset": PUBLISHER_REFERENCE_PROTOCOL[
                        "hle_default_subset"
                    ],
                    "deployment_subset": "text-only"
                    if spec.get("text_only") is True
                    else "full-or-unspecified",
                    "subset_match": spec.get("text_only") is True,
                }
            )
        result[benchmark] = row
    return result


def _markdown(summary: dict[str, Any]) -> str:
    def number(value: Any, digits: int = 2) -> str:
        return "—" if value is None else f"{float(value):.{digits}f}"

    def count_rate(count: Any, rate: Any) -> str:
        count_text = f"{int(count or 0):,}"
        return count_text if rate is None else f"{count_text} ({float(rate):.2%})"

    def protocol_pair(publisher: Any, deployment: Any, match: Any = None) -> str:
        left = "not stated" if publisher is None else str(publisher)
        right = "—" if deployment is None else str(deployment)
        marker = ""
        if match is True:
            marker = " ✓"
        elif match is False and publisher is not None and deployment is not None:
            marker = " ≠"
        return f"{left} → {right}{marker}"

    model_protocol = summary.get("model_protocol") or {}
    coverage = summary.get("suite_coverage") or {}
    suite = summary.get("suite") or {}
    lines = [
        f"# {suite.get('report_title', 'GLM-5.2 evaluation campaign')}",
        "",
        f"Generated: {summary['created_at']}",
        "",
    ]
    if coverage.get("status") == "complete":
        lines.extend(
            [
                f"Suite coverage: **COMPLETE "
                f"{int(coverage.get('selected_count') or 0)}/"
                f"{int(coverage.get('expected_count') or 0)}** required benchmarks.",
                "",
            ]
        )
    else:
        missing = ", ".join(coverage.get("missing_benchmarks") or []) or "unknown"
        lines.extend(
            [
                f"Suite coverage: **PARTIAL "
                f"{int(coverage.get('selected_count') or 0)}/"
                f"{int(coverage.get('expected_count') or 0)}** required benchmarks.",
                f"Missing benchmarks: {missing}.",
                "This is an interim artifact and must not be presented as the final "
                "campaign report.",
                "",
            ]
        )
    lines.extend(
        [
            "## Protocol",
            "",
            f"- Served model: {model_protocol.get('served_model', '—')}",
            f"- Total model context: "
            f"{model_protocol.get('context_length', '—')} tokens",
            f"- Prompt/context safety margin: "
            f"{model_protocol.get('safety_margin_tokens', '—')} tokens",
            f"- Reasoning effort: {model_protocol.get('reasoning_effort', '—')}",
            f"- Thinking enabled: {model_protocol.get('enable_thinking', '—')}",
            "",
            "| Benchmark | Concurrency | Temperature | Top-p | "
            "Max completion tokens |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for benchmark in summary["benchmarks"]:
        protocol = summary["protocol"].get(benchmark) or {}
        lines.append(
            f"| {benchmark} | {protocol.get('configured_concurrency', '—')} | "
            f"{number(protocol.get('temperature'))} | "
            f"{number(protocol.get('top_p'))} | "
            f"{protocol.get('max_completion_tokens', '—')} |"
        )
    lines.extend(
        [
            "",
            "### Scoring protocol seals",
            "",
            "The fingerprint binds the scorer, grader prompt/version, judge route, "
            "model, reasoning effort, temperature, and judge completion ceiling. "
            "A resumable score artifact cannot append rows under a different "
            "fingerprint.",
            "",
            "| Benchmark | Scorer | Grader | Judge | Effort | Judge max tokens | "
            "Fingerprint | Provenance | Legacy rows |",
            "|---|---|---|---|---|---:|---|---|---:|",
        ]
    )
    for benchmark in summary["benchmarks"]:
        record = (summary.get("scoring_protocol") or {}).get(benchmark) or {}
        sealed = record.get("protocol") or {}
        grader = sealed.get("grader") or {}
        judge = sealed.get("judge") or {}
        fingerprint = record.get("sha256")
        lines.append(
            f"| {benchmark} | {sealed.get('scorer', '—')} | "
            f"{grader.get('name', '—')} | {judge.get('model', 'none')} | "
            f"{judge.get('reasoning_effort') or '—'} | "
            f"{judge.get('max_completion_tokens', '—')} | "
            f"`{fingerprint}` | {record.get('provenance', '—')} | "
            f"{int(record.get('legacy_rows_without_fingerprint') or 0):,} |"
            if fingerprint
            else f"| {benchmark} | — | — | — | — | — | unavailable | — | — |"
        )
    lines.extend(
        [
        "",
            "### Request-level context budgets",
            "",
            "These values come from the frozen request manifests after tokenizing "
            "each rendered prompt. A request ceiling can be lower than the nominal "
            "benchmark cap to preserve the total-context safety margin.",
            "",
            "| Benchmark | Prompt tokens p50/p95/max | Request completion ceiling "
            "min/p50/p95/max | Requests below nominal cap |",
            "|---|---:|---:|---:|",
        ]
    )
    for benchmark in summary["benchmarks"]:
        protocol = summary["protocol"].get(benchmark) or {}
        prompts = protocol.get("prompt_tokens_preflight") or {}
        ceilings = protocol.get("request_max_completion_tokens") or {}
        lines.append(
            f"| {benchmark} | {number(prompts.get('p50'), 0)}/"
            f"{number(prompts.get('p95'), 0)}/{number(prompts.get('max'), 0)} | "
            f"{number(ceilings.get('min'), 0)}/{number(ceilings.get('p50'), 0)}/"
            f"{number(ceilings.get('p95'), 0)}/{number(ceilings.get('max'), 0)} | "
            f"{int(protocol.get('requests_below_configured_max_completion_tokens') or 0):,} |"
        )
    lines.extend(
        [
        "",
        "## Quality and deployment-level retention",
        "",
        "Per-benchmark quality scores are primary. The aggregate is restricted to "
        "the protocol-matched AIME, HMMT, and GPQA scope; HLE is reported separately "
        "against its official reference.",
        "Reference deltas measure the complete deployed protocol: weights and serving "
        "infrastructure, 32k context and completion caps, reasoning policy, sampling, "
        "and scorer. They must not be interpreted as isolated quantization loss; the "
            "per-benchmark truncation statistics provide essential attribution context.",
            "",
            "Publisher protocol: the [official GLM-5.2 release]"
            f"({summary['publisher_reference_protocol']['source_url']}) reports "
            "reasoning-task sampling at temperature 1.0 and top-p 0.95 with up to "
            "163,840 generated tokens. It states that unstarred HLE results use the "
            "text-only subset (matching this campaign's modality), while starred "
            "results use the full multimodal set. It names GPT-5.5-medium as the "
            "AIME/HMMT judge. The much smaller local completion ceilings and local "
            "judge/exact-scoring choices remain material protocol differences.",
            "",
            "| Benchmark | HLE subset (publisher → deployment) | Temperature | "
            "Top-p | Generation/completion ceiling | Scorer or judge |",
            "|---|---|---|---|---|---|",
        ]
    )
    for benchmark in summary["benchmarks"]:
        comparison = summary["reference_protocol_comparisons"].get(benchmark) or {}
        subset = (
            protocol_pair(
                comparison.get("publisher_subset"),
                comparison.get("deployment_subset"),
                comparison.get("subset_match"),
            )
            if benchmark == "hle"
            else "—"
        )
        temperature = protocol_pair(
            comparison.get("publisher_temperature"),
            comparison.get("deployment_temperature"),
            comparison.get("temperature_match"),
        )
        top_p = protocol_pair(
            comparison.get("publisher_top_p"),
            comparison.get("deployment_top_p"),
            comparison.get("top_p_match"),
        )
        ceiling = protocol_pair(
            comparison.get("publisher_maximum_generation_tokens"),
            comparison.get("deployment_maximum_completion_tokens"),
            comparison.get("completion_ceiling_match"),
        )
        scorer = protocol_pair(
            comparison.get("publisher_scorer_or_judge"),
            comparison.get("deployment_scorer_or_judge"),
            comparison.get("scorer_comparison") == "match",
        )
        lines.append(
            f"| {benchmark} | {subset} | {temperature} | {top_p} | {ceiling} | "
            f"{scorer} |"
        )
    lines.extend(
        [
            "",
            "A check mark means the documented settings match. A not-equal marker "
            "means they differ. ‘Not stated’ means the publisher release does not "
            "specify that benchmark's scorer, so scorer equivalence is unknown.",
            "",
            "| Benchmark | Metric | Score | 95% CI | Reference | Delta (pp) | Retention |",
        "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for benchmark in summary["benchmarks"]:
        quality = summary["quality"][benchmark]
        interval = quality.get("confidence_interval_95") or [None, None]
        ci = (
            f"{interval[0]:.4f}–{interval[1]:.4f}"
            if interval[0] is not None and interval[1] is not None
            else "—"
        )
        reference = quality.get("official_reference_score")
        delta = quality.get("absolute_delta_percentage_points")
        retention = quality.get("relative_score_retention")
        lines.append(
            f"| {benchmark} | {quality.get('metric', '—')} | "
            f"{quality['score']:.4f} | {ci} | "
            f"{reference:.4f} | {delta:+.2f} | {retention:.4f} |"
            if reference is not None
            else f"| {benchmark} | {quality.get('metric', '—')} | "
            f"{quality['score']:.4f} | {ci} | — | — | — |"
        )
    reference = summary["reference_aggregate"]
    lines.extend(
        [
            "",
            f"- Unweighted macro score over the {reference['benchmarks']} matched "
            f"benchmarks: deployment "
            f"{number(reference.get('macro_deployment_score'), 4)}; publisher "
            f"{number(reference.get('macro_official_reference_score'), 4)}; delta "
            f"{number(reference.get('macro_absolute_delta_percentage_points'))} pp.",
            f"- Macro relative retention over the {reference['benchmarks']} matched "
            f"benchmarks: "
            f"{number(reference.get('macro_relative_score_retention'), 4)}",
            f"- Response-weighted relative retention over those benchmarks: "
            f"{number(reference.get('response_weighted_relative_score_retention'), 4)}",
            "- These cross-benchmark retention values are descriptive deployment-level "
            "comparisons, not isolated AWQ quantization estimates; each benchmark score, "
            "confidence interval, and truncation rate remains primary.",
            "",
            "### Benchmark-specific quality diagnostics",
            "",
            "| Benchmark | Correct/scored | Majority@10 | Pass@10 | "
            "Judge/rule agreement | Macro category accuracy |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for benchmark in summary["benchmarks"]:
        quality = summary["quality"][benchmark]
        lines.append(
            f"| {benchmark} | {int(quality.get('correct') or 0):,}/"
            f"{int(quality.get('scored_responses') or 0):,} | "
            f"{number(quality.get('majority_at_10'), 4)} | "
            f"{number(quality.get('pass_at_10'), 4)} | "
            f"{number(quality.get('judge_rule_agreement'), 4)} | "
            f"{number(quality.get('macro_category_accuracy'), 4)} |"
        )
    lines.append("")
    for benchmark in summary["benchmarks"]:
        quality = summary["quality"][benchmark]
        simpleqa = quality.get("simpleqa")
        if isinstance(simpleqa, dict):
            lines.append(
                f"- {benchmark} grades: correct {number(simpleqa.get('correct'), 4)}, "
                f"incorrect {number(simpleqa.get('incorrect'), 4)}, not attempted "
                f"{number(simpleqa.get('not_attempted'), 4)}, accuracy given attempted "
                f"{number(simpleqa.get('accuracy_given_attempted'), 4)}, F1 "
                f"{number(simpleqa.get('f1'), 4)}."
            )
        calibration = quality.get("calibration")
        if isinstance(calibration, dict):
            lines.append(
                f"- {benchmark} calibration: {int(calibration.get('responses') or 0):,} "
                f"confidence-bearing responses; 100-example-bin RMS error "
                f"{number(calibration.get('rms_error_100_example_bins'), 4)}."
            )
        per_category = quality.get("per_category")
        if isinstance(per_category, dict):
            rendered = ", ".join(
                f"{name}={number(values.get('accuracy'), 4)} "
                f"(n={int(values.get('count') or 0):,})"
                for name, values in sorted(per_category.items())
            )
            lines.append(f"- {benchmark} per-category accuracy: {rendered}.")
        per_answer_type = quality.get("per_answer_type")
        if isinstance(per_answer_type, dict):
            rendered = ", ".join(
                f"{name}={number(values.get('accuracy'), 4)} "
                f"(n={int(values.get('count') or 0):,})"
                for name, values in sorted(per_answer_type.items())
            )
            lines.append(f"- {benchmark} per-answer-type accuracy: {rendered}.")
        cap_strata = quality.get("completion_cap_strata")
        if isinstance(cap_strata, dict):
            cap_hit = cap_strata.get("cap_hit") or {}
            not_cap_hit = cap_strata.get("not_cap_hit") or {}
            lines.append(
                f"- {benchmark} cap-stratified quality: cap-hit "
                f"{int(cap_hit.get('correct') or 0):,}/"
                f"{int(cap_hit.get('responses') or 0):,} "
                f"({number(cap_hit.get('accuracy'), 4)}); non-cap "
                f"{int(not_cap_hit.get('correct') or 0):,}/"
                f"{int(not_cap_hit.get('responses') or 0):,} "
                f"({number(not_cap_hit.get('accuracy'), 4)})."
            )
    performance = summary["campaign_performance"]
    lines.extend(
        [
            "",
            "## Generation performance",
            "",
            f"- Requests: {performance['successful_requests']:,}/"
            f"{performance['requests']:,} successful",
            f"- Prompt tokens: {performance['prompt_tokens']:,}",
            f"- Completion tokens: {performance['completion_tokens']:,}",
            f"- Estimated reasoning tokens: "
            f"{performance['reasoning_tokens_estimate']:,}",
            f"- Estimated visible-answer tokens: "
            f"{performance['visible_tokens_estimate']:,}",
            f"- Observed active generation: "
            f"{performance['observed_active_generation_seconds']:.1f} seconds",
            f"- Aggregate wall output: "
            f"{performance['wall_output_tokens_per_second']:.2f} tok/s",
            f"- Aggregate total tokens: "
            f"{performance['total_tokens_per_second']:.2f} tok/s",
            f"- Reported generation cost: $"
            f"{float(performance.get('reported_generation_cost_usd') or 0.0):.6f} "
            f"across {int(performance.get('generation_cost_reported_responses') or 0):,} "
            "responses"
            + (" (lower bound)" if performance.get("generation_cost_is_lower_bound") else ""),
            f"- Truncated responses: "
            f"{count_rate(performance['truncated_requests'], performance.get('truncated_rate'))}",
            f"- Completion-cap hits: "
            f"{count_rate(performance['completion_cap_hit_requests'], performance.get('completion_cap_hit_rate'))}",
            f"- Unclosed reasoning responses: "
            f"{count_rate(performance['unclosed_reasoning_requests'], performance.get('unclosed_reasoning_rate'))}",
            f"- Finish reasons: "
            + ", ".join(
                f"{name}={int(count):,}"
                for name, count in sorted(performance["finish_reason_counts"].items())
            ),
            "",
            "The aggregate throughput denominators include active generation spans "
            "only. Model loading, scoring, judging, and scheduler wait time are excluded.",
            "",
            "| Benchmark | Requests | Concurrency | Output tok/s | Total tok/s | "
            "Latency p50/p95 (s) | TTFT p50/p95 (s) | Stream decode p50/p95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for benchmark in summary["benchmarks"]:
        row = summary["performance"][benchmark]
        concurrencies = ",".join(
            str(value) for value in (row.get("configured_concurrency_values") or [])
        ) or "—"
        lines.append(
            f"| {benchmark} | {int(row.get('successful_requests') or 0):,}/"
            f"{int(row.get('requests') or 0):,} | {concurrencies} | "
            f"{number(row.get('wall_output_tokens_per_second'))} | "
            f"{number(row.get('total_tokens_per_second'))} | "
            f"{number(row.get('request_latency_seconds_p50'))}/"
            f"{number(row.get('request_latency_seconds_p95'))} | "
            f"{number(row.get('ttft_seconds_p50'), 3)}/"
            f"{number(row.get('ttft_seconds_p95'), 3)} | "
            f"{number(row.get('request_stream_decode_tokens_per_second_p50'))}/"
            f"{number(row.get('request_stream_decode_tokens_per_second_p95'))} |"
        )
    lines.extend(
        [
            "",
            "Output tok/s is all completion tokens divided by the benchmark's active "
            "wall span. Total tok/s adds prompt tokens to that numerator. Stream decode "
            "tok/s is measured within individual streamed requests after the first "
            "output token, so it is a per-request latency metric rather than aggregate "
            "server capacity.",
            "",
            "### Truncation and token-shape details",
            "",
            "Rates use successful requests as the denominator. Reasoning and visible "
            "token counts are tokenizer-based estimates derived from the response "
            "reasoning delimiters.",
            "",
            "| Benchmark | Completion p50/p95/max | Reasoning p50/p95 | Visible p50/p95 | "
            "Truncated | Cap hits | Unclosed reasoning |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for benchmark in summary["benchmarks"]:
        row = summary["performance"][benchmark]
        lines.append(
            f"| {benchmark} | "
            f"{number(row.get('completion_tokens_per_request_p50'), 0)}/"
            f"{number(row.get('completion_tokens_per_request_p95'), 0)}/"
            f"{number(row.get('completion_tokens_per_request_max'), 0)} | "
            f"{number(row.get('reasoning_tokens_per_request_p50'), 0)}/"
            f"{number(row.get('reasoning_tokens_per_request_p95'), 0)} | "
            f"{number(row.get('visible_tokens_per_request_p50'), 0)}/"
            f"{number(row.get('visible_tokens_per_request_p95'), 0)} | "
            f"{count_rate(row.get('truncated_requests'), row.get('truncated_rate'))} | "
            f"{count_rate(row.get('completion_cap_hit_requests'), row.get('completion_cap_hit_rate'))} | "
            f"{count_rate(row.get('unclosed_reasoning_requests'), row.get('unclosed_reasoning_rate'))} |"
        )
    lines.extend(
        [
            "",
            "## External judge usage",
            "",
            "Reported cost includes every retained successful or failed score record "
            "for which the API returned a cost field. Preflights are excluded. A "
            "nonzero unavailable-usage count means the cost and token totals are a "
            "lower bound even though the API-call count is known.",
            "",
            "| Model | Benchmarks | Judged responses | API attempts | Prompt tokens | "
            "Completion tokens | Failed score rows | Usage unavailable attempts | "
            "Reported cost (USD) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model, usage in sorted(summary["judge_usage_by_model"].items()):
        lines.append(
            f"| {model} | {int(usage.get('benchmarks') or 0):,} | "
            f"{int(usage.get('judged_responses') or 0):,} | "
            f"{int(usage.get('api_attempts') or 0):,} | "
            f"{int(usage.get('prompt_tokens') or 0):,} | "
            f"{int(usage.get('completion_tokens') or 0):,} | "
            f"{int(usage.get('failed_score_rows') or 0):,} | "
            f"{int(usage.get('usage_unavailable_api_attempts') or 0):,} | "
            f"{float(usage.get('reported_cost_usd') or 0.0):.6f} |"
        )
    routing = summary.get("generation_routing_provenance") or {}
    routed = {name: record for name, record in routing.items() if isinstance(record, dict)}
    if routed:
        lines.extend(
            [
                "",
                "## Control routing provenance",
                "",
                "| Benchmark | Requested model | Response models | Response providers | "
                "Quantization filter | Fallbacks | Validated rows | Fingerprint |",
                "|---|---|---|---|---|---|---:|---|",
            ]
        )
        for benchmark, record in routed.items():
            protocol = record.get("protocol") or {}
            preferences = protocol.get("provider_preferences") or {}
            lines.append(
                f"| {benchmark} | {protocol.get('requested_model', '—')} | "
                f"{', '.join(record.get('response_models') or []) or '—'} | "
                f"{', '.join(record.get('response_providers') or []) or '—'} | "
                f"{', '.join(preferences.get('quantizations') or []) or '—'} | "
                f"{preferences.get('allow_fallbacks', '—')} | "
                f"{int(record.get('validated_successful_rows') or 0):,} | "
                f"`{record.get('sha256')}` |"
            )
    artifacts = summary.get("artifacts") or {}
    config_artifact = artifacts.get("config")
    lines.extend(["", "## Artifact provenance", "", f"- Run directory: `{summary['run_dir']}`"])
    if isinstance(config_artifact, dict):
        lines.append(
            f"- Config: `{config_artifact.get('path')}`; SHA-256 "
            f"`{config_artifact.get('sha256')}`."
        )
    lines.append(
        "- Each benchmark summary seals the manifest, generations, scores, and "
        "their three metadata sidecars; campaign assembly rehashes all six before "
        "accepting the summary."
    )
    for benchmark, artifact in sorted(
        (artifacts.get("benchmark_reports") or {}).items()
    ):
        lines.append(
            f"- {benchmark} report summary: `{artifact.get('path')}`; SHA-256 "
            f"`{artifact.get('sha256')}`."
        )
    lines.append("")
    return "\n".join(lines)


def build_campaign_report(
    config: dict[str, Any],
    run_dir: str | Path,
    output_dir: str | Path,
    *,
    benchmarks: Iterable[str] | None = None,
    require_complete_suite: bool = False,
) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    output_dir = Path(output_dir).resolve()
    suite = suite_config(config)
    names = list(benchmarks or default_benchmarks(config))
    if not names:
        raise RuntimeError("campaign report requires at least one benchmark")
    unknown = [name for name in names if name not in config["benchmarks"]]
    if unknown:
        raise RuntimeError(f"unknown campaign benchmarks: {', '.join(unknown)}")
    if len(set(names)) != len(names):
        raise RuntimeError("campaign benchmark list contains duplicates")

    expected_names = list(suite["required_benchmarks"])
    missing_names = [name for name in expected_names if name not in names]
    selected_required = [name for name in names if name in expected_names]
    optional_selected = [name for name in names if name in suite["optional_benchmarks"]]
    suite_coverage = {
        "status": (
            "complete"
            if not missing_names
            else "partial"
        ),
        "selected_count": len(selected_required),
        "expected_count": len(expected_names),
        "selected_benchmarks": names,
        "expected_benchmarks": expected_names,
        "missing_benchmarks": missing_names,
        "optional_selected_benchmarks": optional_selected,
    }
    if require_complete_suite and suite_coverage["status"] != "complete":
        raise RuntimeError(
            "complete campaign report required, but selected suite is missing: "
            + ", ".join(missing_names)
        )

    reports: dict[str, dict[str, Any]] = {}
    report_artifacts: dict[str, dict[str, str]] = {}
    for name in names:
        report, path = _verify_benchmark_summary(run_dir, name)
        reports[name] = report
        report_artifacts[name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
        }

    quality = {name: _quality_row(reports[name]) for name in names}
    performance = {name: _performance_row(reports[name]) for name in names}
    protocol = {name: reports[name].get("protocol") or {} for name in names}
    scoring_protocol = {
        name: reports[name].get("scoring_protocol") for name in names
    }
    generation_routing_provenance = {
        name: reports[name].get("generation_routing_provenance") for name in names
    }
    if suite["role"] == "control":
        missing_routing = [
            name
            for name, record in generation_routing_provenance.items()
            if not isinstance(record, dict)
        ]
        if missing_routing:
            raise RuntimeError(
                "control benchmark reports lack routing provenance: "
                + ", ".join(missing_routing)
            )
    references = {
        name: {
            "score": quality[name]["score"],
            "official_reference_score": quality[name]["official_reference_score"],
            "absolute_delta_percentage_points": quality[name][
                "absolute_delta_percentage_points"
            ],
            "relative_score_retention": quality[name]["relative_score_retention"],
        }
        for name in names
        if "official_reference_score" in quality[name]
    }
    reference_protocol_comparisons = _reference_protocol_comparisons(
        config, protocol, references
    )

    numeric_totals = (
        "requests",
        "successful_requests",
        "failed_requests",
        "truncated_requests",
        "length_finished_requests",
        "completion_cap_hit_requests",
        "unclosed_reasoning_requests",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens_estimate",
        "visible_tokens_estimate",
    )
    campaign_performance = {
        key: sum(int(performance[name].get(key) or 0) for name in names)
        for key in numeric_totals
    }
    finish_reason_counts: Counter[str] = Counter()
    for name in names:
        finish_reason_counts.update(performance[name].get("finish_reason_counts") or {})
    campaign_performance["finish_reason_counts"] = dict(
        sorted(finish_reason_counts.items())
    )
    active_seconds = sum(
        float(performance[name].get("observed_active_run_seconds") or 0.0)
        for name in names
    )
    campaign_performance["observed_active_generation_seconds"] = active_seconds
    completion_tokens = campaign_performance["completion_tokens"]
    prompt_tokens = campaign_performance["prompt_tokens"]
    campaign_performance["wall_output_tokens_per_second"] = (
        completion_tokens / active_seconds if active_seconds > 0 else None
    )
    campaign_performance["total_tokens_per_second"] = (
        (prompt_tokens + completion_tokens) / active_seconds
        if active_seconds > 0
        else None
    )
    campaign_performance["reported_generation_cost_usd"] = sum(
        float(performance[name].get("reported_generation_cost_usd") or 0.0)
        for name in names
    )
    campaign_performance["generation_cost_reported_responses"] = sum(
        int(performance[name].get("generation_cost_reported_responses") or 0)
        for name in names
    )
    campaign_performance["generation_cost_is_lower_bound"] = any(
        bool(performance[name].get("generation_cost_is_lower_bound"))
        for name in names
    )
    successful = campaign_performance["successful_requests"]
    for count_key, rate_key in (
        ("truncated_requests", "truncated_rate"),
        ("completion_cap_hit_requests", "completion_cap_hit_rate"),
        ("unclosed_reasoning_requests", "unclosed_reasoning_rate"),
    ):
        campaign_performance[rate_key] = (
            campaign_performance[count_key] / successful if successful else None
        )

    judge_by_model: dict[str, dict[str, Any]] = {}
    for name in names:
        usage = reports[name].get("judge_usage") or {}
        for model in usage.get("models", []):
            totals = judge_by_model.setdefault(
                str(model),
                {
                    "benchmarks": 0,
                    "judged_responses": 0,
                    "api_attempts": 0,
                    "failed_score_rows": 0,
                    "usage_unavailable_api_attempts": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "reported_cost_usd": 0.0,
                    "cost_reported_responses": 0,
                    "reported_cost_is_lower_bound": False,
                },
            )
            totals["benchmarks"] += 1
            for key in (
                "judged_responses",
                "api_attempts",
                "failed_score_rows",
                "usage_unavailable_api_attempts",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "cost_reported_responses",
            ):
                totals[key] += int(usage.get(key, 0) or 0)
            totals["reported_cost_usd"] += float(
                usage.get("reported_cost_usd", 0.0) or 0.0
            )
            totals["reported_cost_is_lower_bound"] = bool(
                totals["reported_cost_is_lower_bound"]
                or usage.get("reported_cost_is_lower_bound")
            )

    matched_reference_names = [
        name for name in suite["matched_benchmarks"] if name in references
    ]
    matched_references = {
        name: references[name] for name in matched_reference_names
    }
    retention_values = [
        float(row["relative_score_retention"])
        for row in matched_references.values()
    ]
    deployment_scores = [float(row["score"]) for row in matched_references.values()]
    official_scores = [
        float(row["official_reference_score"])
        for row in matched_references.values()
    ]
    macro_deployment_score = (
        sum(deployment_scores) / len(deployment_scores) if deployment_scores else None
    )
    macro_official_reference_score = (
        sum(official_scores) / len(official_scores) if official_scores else None
    )
    reference_responses = sum(
        int(quality[name]["scored_responses"]) for name in matched_references
    )
    observed_reference_correct = sum(
        int(quality[name]["correct"]) for name in matched_references
    )
    expected_reference_correct = sum(
        float(quality[name]["official_reference_score"])
        * int(quality[name]["scored_responses"])
        for name in matched_references
    )
    reference_aggregate = {
        "benchmarks": len(matched_references),
        "benchmark_names": matched_reference_names,
        "macro_deployment_score": macro_deployment_score,
        "macro_official_reference_score": macro_official_reference_score,
        "macro_absolute_delta_percentage_points": (
            (macro_deployment_score - macro_official_reference_score) * 100
            if macro_deployment_score is not None
            and macro_official_reference_score is not None
            else None
        ),
        "macro_relative_score_retention": (
            macro_deployment_score / macro_official_reference_score
            if macro_deployment_score is not None
            and macro_official_reference_score
            else None
        ),
        "mean_per_benchmark_relative_score_retention": (
            sum(retention_values) / len(retention_values) if retention_values else None
        ),
        "response_weighted_relative_score_retention": (
            observed_reference_correct / expected_reference_correct
            if expected_reference_correct
            else None
        ),
        "responses": reference_responses,
        "note": (
            "These descriptive summaries are restricted to the protocol-matched AIME, "
            "HMMT, and GPQA control scope. They are not an official combined metric or "
            "an isolated quantization estimate. HLE is reported separately against its "
            "official reference."
        ),
    }

    config_path = Path(str(config.get("_config_path", "")))
    config_artifact = None
    if config_path.is_file():
        config_artifact = {
            "path": str(config_path.resolve()),
            "sha256": sha256_file(config_path),
        }
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "benchmarks": names,
        "suite": suite,
        "suite_coverage": suite_coverage,
        "model_protocol": {
            key: config.get("model", {}).get(key)
            for key in (
                "served_model",
                "context_length",
                "safety_margin_tokens",
                "reasoning_effort",
                "enable_thinking",
            )
        },
        "protocol": protocol,
        "scoring_protocol": scoring_protocol,
        "generation_routing_provenance": generation_routing_provenance,
        "publisher_reference_protocol": dict(PUBLISHER_REFERENCE_PROTOCOL),
        "reference_protocol_comparisons": reference_protocol_comparisons,
        "quality": quality,
        "reference_comparisons": references,
        "reference_aggregate": reference_aggregate,
        "performance": performance,
        "campaign_performance": campaign_performance,
        "judge_usage_by_model": judge_by_model,
        "artifacts": {
            "config": config_artifact,
            "benchmark_reports": report_artifacts,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    markdown = _markdown(summary)
    atomic_write_json(output_dir / "summary.json", summary)
    (output_dir / "report.md").write_text(markdown, encoding="utf-8")
    (output_dir / "report.html").write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>"
        + html.escape(suite["report_title"])
        + "</title><style>body{font-family:sans-serif;max-width:1100px;"
        "margin:2rem auto}pre{white-space:pre-wrap}</style></head><body><pre>"
        + html.escape(markdown)
        + "</pre></body></html>\n",
        encoding="utf-8",
    )
    return summary
