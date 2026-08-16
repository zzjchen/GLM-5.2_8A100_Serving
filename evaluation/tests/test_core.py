from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.glm52_eval.campaign import (
    _markdown,
    _reference_protocol_comparisons,
    build_campaign_report,
)
from evaluation.glm52_eval.config import default_benchmarks, load_config, suite_config
from evaluation.glm52_eval.data import CORE_DATASETS, _selected_datasets
from evaluation.glm52_eval.io import (
    atomic_write_jsonl,
    sha256_file,
    stable_hash,
    truncate_incomplete_jsonl_tail,
)
from evaluation.glm52_eval.manifest import build_manifest, reuse_manifests
from evaluation.glm52_eval.pilot import validate_pilot
from evaluation.glm52_eval.progress import build_progress
from evaluation.glm52_eval.report import _judge_metrics, _quality_metrics, build_report
from evaluation.glm52_eval.sampler import (
    OpenAICompatibleSampler,
    RoutingProvenanceError,
    _bounded_results,
    _read_resumable_status,
    _validate_previous_output_seal,
    generation_routing_protocol,
    scoreable_generation_view,
    split_reasoning,
    validate_generation_routing_metadata,
)
from evaluation.glm52_eval.scoring import (
    JudgeClient,
    JudgeAccountingError,
    _extract_choice,
    _judge_with_parse,
    _math_answers_equivalent,
    _normalize_math_answer,
    _parse_hle_judge,
    _parse_simpleqa,
    _score_one,
    _validated_score_status,
    preflight_judges,
    score,
)


def test_public_configs_define_core_extended_and_control_boundaries() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    core = load_config(config_dir / "glm52_awq_32k_high.example.yaml")
    extended = load_config(
        config_dir / "glm52_awq_32k_high_extended.example.yaml"
    )
    control = load_config(config_dir / "glm52_openrouter_control_32k.example.yaml")

    self_served = ["aime_2026", "hmmt_feb_2026", "gpqa_diamond", "hle"]
    matched = ["aime_2026", "hmmt_feb_2026", "gpqa_diamond"]
    assert default_benchmarks(core) == self_served
    assert list(core["benchmarks"]) == [
        "hle",
        "aime_2026",
        "hmmt_feb_2026",
        "gpqa_diamond",
    ]
    assert default_benchmarks(extended) == self_served
    assert suite_config(extended)["optional_benchmarks"] == [
        "simpleqa_verified",
        "mmlu_pro",
    ]
    assert {"simpleqa_verified", "mmlu_pro"} <= set(extended["benchmarks"])
    assert default_benchmarks(control) == matched
    assert list(control["benchmarks"]) == matched
    assert suite_config(core)["matched_benchmarks"] == matched
    assert suite_config(control)["role"] == "control"
    assert _selected_datasets(None) == list(CORE_DATASETS) == self_served


def test_split_reasoning_raw_vllm_output() -> None:
    reasoning, visible, closed = split_reasoning(
        "work through it</think>\nAnswer: B", "", True
    )
    assert reasoning == "work through it"
    assert visible == "Answer: B"
    assert closed is True


def test_split_reasoning_detects_unclosed_thinking() -> None:
    reasoning, visible, closed = split_reasoning("unfinished reasoning", "", True)
    assert reasoning == "unfinished reasoning"
    assert visible == ""
    assert closed is False


def test_manifest_dynamic_context_budget_and_minimum_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeTokenizer:
        prompt_tokens = 5475

        def apply_chat_template(self, *args, **kwargs):
            return [0] * self.prompt_tokens

    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        "evaluation.glm52_eval.manifest._base_examples",
        lambda config, benchmark, limit: (
            [
                {
                    "example_id": "long",
                    "question": "question",
                    "answer": "answer",
                    "answer_type": "exactMatch",
                    "raw_subject": "subject",
                    "category": "Math",
                }
            ],
            {"dataset_path": "fixture", "dataset_sha256": "fixture-sha"},
        ),
    )
    monkeypatch.setattr(
        "evaluation.glm52_eval.manifest._tokenizer", lambda model: tokenizer
    )
    config = {
        "data_root": str(tmp_path),
        "model": {
            "tokenizer_path": "fixture",
            "context_length": 32768,
            "safety_margin_tokens": 512,
            "reasoning_effort": "high",
            "enable_thinking": True,
        },
        "judges": {},
        "benchmarks": {
            "hle": {
                "repeats": 1,
                "metric": "acc_at_1",
                "scorer": "hle_judge",
                "temperature": 1.0,
                "top_p": 0.95,
                "max_completion_tokens": 28000,
                "minimum_completion_tokens": 4096,
            }
        },
    }

    manifest_path = tmp_path / "manifest.jsonl"
    metadata = build_manifest(config, "hle", manifest_path)
    request = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert metadata["requests"] == 1
    assert request["prompt_tokens_preflight"] == 5475
    assert request["generation"]["max_completion_tokens"] == 26781
    assert (
        request["prompt_tokens_preflight"]
        + request["generation"]["max_completion_tokens"]
        + config["model"]["safety_margin_tokens"]
        == config["model"]["context_length"]
    )

    tokenizer.prompt_tokens = 28161
    with pytest.raises(ValueError, match="leaves only 4095 completion tokens"):
        build_manifest(config, "hle", tmp_path / "too-long.jsonl")


def test_hle_quality_reports_category_and_answer_type() -> None:
    requests = [
        {
            "request_id": "hle:a:r00",
            "example_id": "a",
            "metadata": {"category": "Math", "answer_type": "exactMatch"},
        },
        {
            "request_id": "hle:b:r00",
            "example_id": "b",
            "metadata": {"category": "Math", "answer_type": "multipleChoice"},
        },
        {
            "request_id": "hle:c:r00",
            "example_id": "c",
            "metadata": {"category": "Physics", "answer_type": "exactMatch"},
        },
    ]
    scores = {
        request["request_id"]: {
            "request_id": request["request_id"],
            "example_id": request["example_id"],
            "status": "ok",
            "score": request["example_id"] != "b",
            "confidence": 80,
        }
        for request in requests
    }
    generations = {
        request["request_id"]: {
            "status": "ok",
            "finish_reason": "stop",
            "tokens": {"completion": 10},
            "max_completion_tokens": 100,
        }
        for request in requests
    }
    quality = _quality_metrics(
        "hle", {"metric": "acc_at_1"}, requests, scores, generations
    )
    assert quality["per_category"] == {
        "Math": {"accuracy": 0.5, "count": 2},
        "Physics": {"accuracy": 1.0, "count": 1},
    }
    assert quality["macro_category_accuracy"] == 0.75
    assert quality["per_answer_type"] == {
        "exactMatch": {"accuracy": 1.0, "count": 2},
        "multipleChoice": {"accuracy": 0.0, "count": 1},
    }
    assert quality["calibration"] == {
        "responses": 3,
        "rms_error_100_example_bins": pytest.approx(2 / 15),
    }


def test_simpleqa_quality_reports_grades_attempted_accuracy_and_f1() -> None:
    grades = ["correct", "incorrect", "not_attempted", "incorrect"]
    requests = [
        {"request_id": f"simpleqa:{index}:r00", "example_id": str(index)}
        for index in range(len(grades))
    ]
    scores = {
        request["request_id"]: {
            "request_id": request["request_id"],
            "example_id": request["example_id"],
            "status": "ok",
            "score": grade == "correct",
            "grade": grade,
        }
        for request, grade in zip(requests, grades)
    }
    generations = {
        request["request_id"]: {
            "status": "ok",
            "finish_reason": "stop",
            "tokens": {"completion": 10},
            "max_completion_tokens": 100,
        }
        for request in requests
    }

    quality = _quality_metrics(
        "simpleqa_verified",
        {"metric": "acc_at_1"},
        requests,
        scores,
        generations,
    )

    assert quality["score"] == 0.25
    assert quality["simpleqa"] == {
        "correct": 0.25,
        "incorrect": 0.5,
        "not_attempted": 0.25,
        "attempted": 0.75,
        "accuracy_given_attempted": pytest.approx(1 / 3),
        "f1": pytest.approx(2 / 7),
    }


def test_mmlu_quality_reports_micro_and_macro_category_accuracy() -> None:
    categories = ["STEM", "STEM", "humanities", "humanities"]
    outcomes = [True, False, True, True]
    requests = [
        {
            "request_id": f"mmlu:{index}:r00",
            "example_id": str(index),
            "metadata": {"category": category},
        }
        for index, category in enumerate(categories)
    ]
    scores = {
        request["request_id"]: {
            "request_id": request["request_id"],
            "example_id": request["example_id"],
            "status": "ok",
            "score": outcome,
        }
        for request, outcome in zip(requests, outcomes)
    }
    generations = {
        request["request_id"]: {
            "status": "ok",
            "finish_reason": "stop",
            "tokens": {"completion": 10},
            "max_completion_tokens": 100,
        }
        for request in requests
    }

    quality = _quality_metrics(
        "mmlu_pro", {"metric": "acc_at_1"}, requests, scores, generations
    )

    assert quality["score"] == 0.75
    assert quality["per_category"] == {
        "STEM": {"accuracy": 0.5, "count": 2},
        "humanities": {"accuracy": 1.0, "count": 2},
    }
    assert quality["macro_category_accuracy"] == 0.75


def test_extracts_last_visible_choice() -> None:
    assert _extract_choice("Answer: A\ncorrection\nAnswer: D", "gpqa_diamond") == "D"
    assert _extract_choice("The answer is (I)", "mmlu_pro") == "I"
    assert _extract_choice("Answer: B\nLater, the answer is (C)", "mmlu_pro") == "C"


def test_judge_parsers_are_strict() -> None:
    parsed = _parse_hle_judge(
        '{"extracted_final_answer":"4","reasoning":"match","correct":"yes",'
        '"confidence":82,"strict":true}'
    )
    assert parsed["correct"] == "yes"
    assert _parse_simpleqa(" A ") == "A"
    with pytest.raises(ValueError):
        _parse_simpleqa("CORRECT")
    with pytest.raises(ValueError, match="confidence must be an integer"):
        _parse_hle_judge(
            '{"extracted_final_answer":"4","reasoning":"match","correct":"yes",'
            '"strict":true}'
        )


def test_judge_parse_retry_accumulates_all_usage() -> None:
    class FakeJudge:
        def __init__(self):
            self.responses = iter(
                [
                    ("not-json", {"prompt_tokens": 10, "completion_tokens": 2,
                                  "total_tokens": 12,
                                  "completion_tokens_details": {"reasoning_tokens": 1}}, 1),
                    ('{"answer":"ok"}', {"prompt_tokens": 10, "completion_tokens": 4,
                                           "total_tokens": 14,
                                           "completion_tokens_details": {"reasoning_tokens": 3}}, 1),
                ]
            )

        def complete(self, prompt):
            return next(self.responses)

    parsed, raw, usage, attempts, usage_unavailable = _judge_with_parse(
        FakeJudge(), "prompt", lambda text: json.loads(text)
    )
    assert parsed == {"answer": "ok"}
    assert raw == '{"answer":"ok"}'
    assert attempts == 2
    assert usage_unavailable == 0
    assert usage["prompt_tokens"] == 20
    assert usage["completion_tokens"] == 6
    assert usage["total_tokens"] == 26
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 4


def test_judge_client_retries_empty_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(["", "", '{"answer":"ok"}'])
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=next(responses))
                    )
                ],
                usage={"prompt_tokens": 10, "completion_tokens": 2},
            )

    client = JudgeClient.__new__(JudgeClient)
    client.config = {
        "model": "judge-model",
        "max_attempts": 3,
        "max_completion_tokens": 100,
    }
    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    monkeypatch.setattr("evaluation.glm52_eval.scoring.time.sleep", lambda _: None)

    content, usage, attempts = client.complete("prompt")
    assert content == '{"answer":"ok"}'
    assert attempts == 3
    assert len(calls) == 3
    assert usage["prompt_tokens"] == 10


def test_judge_parse_failure_retains_attempt_and_usage_accounting() -> None:
    class FakeJudge:
        config = {"model": "judge-model", "reasoning_effort": "high"}

        def __init__(self):
            self.calls = 0

        def complete(self, prompt):
            self.calls += 1
            return (
                "not-json",
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                    "cost": 0.01,
                },
                1,
            )

    result = _score_one(
        {
            "request_id": "hle:x:r00",
            "benchmark": "hle",
            "example_id": "x",
            "repeat_index": 0,
            "messages": [{"role": "user", "content": "question"}],
            "reference": "answer",
        },
        {
            "status": "ok",
            "finish_reason": "stop",
            "visible_output": "answer",
            "reasoning_closed": True,
            "truncated": False,
        },
        "hle_judge",
        FakeJudge(),
    )

    assert result["status"] == "judge_error"
    assert result["error_type"] == "ValueError"
    assert result["judge_failure"] == {
        "model": "judge-model",
        "reasoning_effort": "high",
        "attempts": 2,
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 4,
            "total_tokens": 24,
            "cost": 0.02,
        },
        "usage_unavailable_api_attempts": 0,
    }


def test_judge_transport_failure_preserves_prior_parse_usage() -> None:
    class FakeJudge:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt):
            self.calls += 1
            if self.calls == 1:
                return (
                    "not-json",
                    {
                        "prompt_tokens": 10,
                        "completion_tokens": 2,
                        "total_tokens": 12,
                        "cost": 0.01,
                    },
                    1,
                )
            raise JudgeAccountingError(
                RuntimeError("transport failed"),
                attempts=3,
                usage_unavailable_api_attempts=3,
            )

    with pytest.raises(JudgeAccountingError) as captured:
        _judge_with_parse(FakeJudge(), "prompt", lambda text: json.loads(text))

    error = captured.value
    assert error.cause_type == "RuntimeError"
    assert error.attempts == 4
    assert error.usage_unavailable_api_attempts == 3
    assert error.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "cost": 0.01,
    }


def test_judge_metrics_accounts_for_legacy_failed_parse_attempts(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scores.jsonl"
    atomic_write_jsonl(
        path,
        [
            {
                "request_id": "hmmt:x:r00",
                "status": "judge_error",
                "error_type": "JSONDecodeError",
            },
            {
                "request_id": "hmmt:x:r00",
                "status": "ok",
                "judge": {
                    "model": "judge-model",
                    "attempts": 1,
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 4,
                        "cost": 0.01,
                    },
                },
            },
        ],
    )

    usage = _judge_metrics(path, {"hmmt:x:r00"})

    assert usage is not None
    assert usage["models"] == ["judge-model"]
    assert usage["judged_responses"] == 1
    assert usage["api_attempts"] == 3
    assert usage["failed_score_rows"] == 1
    assert usage["usage_unavailable_api_attempts"] == 2
    assert usage["prompt_tokens"] == 10
    assert usage["completion_tokens"] == 4
    assert usage["total_tokens"] == 14
    assert usage["reported_cost_usd"] == 0.01
    assert usage["reported_cost_is_lower_bound"] is True


def test_math_normalization() -> None:
    assert _normalize_math_answer("$\\boxed{007}$") == "7"
    assert _normalize_math_answer("\\dfrac{1}{2}") == "\\frac{1}{2}"
    assert _normalize_math_answer(r"\(\boxed{62}\)") == "62"
    assert _normalize_math_answer(r"\[ 50 \]") == "50"


@pytest.mark.parametrize(
    ("candidate", "reference"),
    [
        (r"\(\boxed{\frac72}\)", r"\frac{7}{2}"),
        (r"\sqrt[3]{\frac{3-\sqrt6}{3}}", r"(3+\sqrt{6})^{-1/3}"),
        (r"\frac{50(2^{101}-2)}{2^{101}-1}", r"50(1-\frac{1}{2^{101}-1})"),
        (r"\boxed{\frac{4-\pi}{2}}", r"2-\frac{\pi}{2}"),
        (r"\boxed{5\sqrt5}", r"5\sqrt{5}"),
        (r"\boxed{\frac{7\sqrt3}{3}}", r"\frac{7}{3}\sqrt{3}"),
        (r"\frac{2\sqrt{435}}{3}", r"\frac{\sqrt{1740}}{3}"),
        (
            r"\(\displaystyle BC=\sqrt{\frac{580}{3}}=\frac{2\sqrt{435}}{3}\)",
            r"\frac{\sqrt{1740}}{3}",
        ),
    ],
)
def test_math_equivalence(candidate: str, reference: str) -> None:
    assert _math_answers_equivalent(candidate, reference)


def test_math_equivalence_rejects_different_values_and_unsupported_syntax() -> None:
    assert not _math_answers_equivalent(r"\frac{2}{3}", r"\frac{3}{2}")
    assert not _math_answers_equivalent(r"\text{anything}", "anything")
    assert not _math_answers_equivalent("x=1=2", "2")
    assert not _math_answers_equivalent(r"x=\frac{2}{3}", r"\frac{3}{2}")


def test_truncated_generation_is_incorrect_without_judge() -> None:
    request = {
        "request_id": "hle:x:r00",
        "benchmark": "hle",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "answer",
    }
    generation = {
        "status": "ok",
        "finish_reason": "length",
        "visible_output": "",
        "truncated": True,
    }
    score = _score_one(request, generation, "hle_judge", None)
    assert score["status"] == "ok"
    assert score["score"] is False


def test_validated_control_recovers_markerless_raw_response() -> None:
    generation = {
        "status": "ok",
        "finish_reason": "stop",
        "raw_output": "Explanation: work\n\nAnswer: B",
        "reasoning_output": "Explanation: work\n\nAnswer: B",
        "visible_output": "",
        "reasoning_closed": False,
        "truncated": True,
        "routing_provenance": {"validated": True},
    }
    visible, truncated, recovered = scoreable_generation_view(generation)
    assert visible.endswith("Answer: B")
    assert truncated is False
    assert recovered is True

    result = _score_one(
        {
            "request_id": "gpqa:x:r00",
            "benchmark": "gpqa_diamond",
            "example_id": "x",
            "repeat_index": 0,
            "messages": [{"role": "user", "content": "question"}],
            "reference": "B",
        },
        generation,
        "exact_choice",
        None,
    )
    assert result["score"] is True
    assert result["response_recovered_from_raw"] is True


def test_scoring_refuses_incomplete_generation_before_writing(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    atomic_write_jsonl(
        manifest_path,
        [
            {
                "request_id": "gpqa:x:r00",
                "benchmark": "gpqa_diamond",
                "example_id": "x",
                "repeat_index": 0,
                "messages": [{"role": "user", "content": "question"}],
                "reference": "A",
            }
        ],
    )
    atomic_write_jsonl(
        generations_path,
        [
                {
                    "request_id": "gpqa:x:r00",
                    "status": "ok",
                    "finish_reason": "stop",
                    "visible_output": "Answer: A",
                    "truncated": False,
                    "manifest_sha256": sha256_file(manifest_path),
                }
        ],
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": sha256_file(manifest_path),
                "complete": False,
            }
        ),
        encoding="utf-8",
    )
    benchmark = {
        "name": "gpqa_diamond",
        "scorer": "exact_choice",
        "concurrency": 1,
    }

    with pytest.raises(RuntimeError, match="generation is incomplete"):
        score({}, benchmark, manifest_path, generations_path, scores_path)

    assert not scores_path.exists()
    assert not scores_path.with_suffix(".jsonl.meta.json").exists()
    assert not scores_path.with_suffix(".jsonl.generation.sqlite").exists()


def test_scoring_accepts_matching_complete_generation(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    atomic_write_jsonl(
        manifest_path,
        [
            {
                "request_id": "gpqa:x:r00",
                "benchmark": "gpqa_diamond",
                "example_id": "x",
                "repeat_index": 0,
                "messages": [{"role": "user", "content": "question"}],
                "reference": "A",
            }
        ],
    )
    atomic_write_jsonl(
        generations_path,
        [
            {
                "request_id": "gpqa:x:r00",
                "status": "ok",
                "finish_reason": "stop",
                "visible_output": "Answer: A",
                "truncated": False,
                "manifest_sha256": sha256_file(manifest_path),
            }
        ],
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": sha256_file(manifest_path),
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    benchmark = {
        "name": "gpqa_diamond",
        "scorer": "exact_choice",
        "concurrency": 1,
    }

    result = score({}, benchmark, manifest_path, generations_path, scores_path)

    assert result["complete"] is True
    scored = [json.loads(line) for line in scores_path.read_text().splitlines()]
    assert len(scored) == 1
    assert scored[0]["score"] is True
    score_metadata = json.loads(
        scores_path.with_suffix(".jsonl.meta.json").read_text(encoding="utf-8")
    )
    assert score_metadata["scoring_protocol"] == {
        "schema_version": 1,
        "scorer": "exact_choice",
        "grader": {"name": "exact_choice_v1"},
    }
    assert (
        scored[0]["scoring_protocol_hash"]
        == score_metadata["scoring_protocol_hash"]
    )
    assert score_metadata["scoring_protocol_provenance"] == "captured_before_scoring"
    assert score_metadata["legacy_rows_without_scoring_protocol"] == 0
    assert score_metadata["generations_sha256"] == sha256_file(generations_path)
    assert score_metadata["output_sha256"] == sha256_file(scores_path)

    partial_fragment = b'{"request_id":"interrupted"'
    with scores_path.open("ab") as handle:
        handle.write(partial_fragment)
    interrupted_metadata = dict(score_metadata)
    interrupted_metadata["complete"] = False
    interrupted_metadata.pop("output_sha256")
    scores_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(interrupted_metadata), encoding="utf-8"
    )

    resumed = score({}, benchmark, manifest_path, generations_path, scores_path)

    assert resumed["complete"] is True
    assert resumed["requests_attempted_this_run"] == 0
    assert resumed["runs"][-1]["discarded_incomplete_tail_bytes"] == len(
        partial_fragment
    )
    assert scores_path.read_bytes().endswith(b"\n")
    assert len(scores_path.read_text(encoding="utf-8").splitlines()) == 1

    atomic_write_jsonl(
        scores_path,
        [
            *scored,
            {
                **scored[0],
                "score": False,
                "grade": "incorrect",
            },
        ],
    )
    with pytest.raises(RuntimeError, match="sealed score artifact has changed"):
        score({}, benchmark, manifest_path, generations_path, scores_path)


def test_scoring_refuses_changed_protocol_with_existing_scores(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    request = {
        "request_id": "gpqa:x:r00",
        "benchmark": "gpqa_diamond",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "A",
    }
    atomic_write_jsonl(manifest_path, [request])
    atomic_write_jsonl(
        generations_path,
        [
                {
                    "request_id": request["request_id"],
                    "status": "ok",
                    "finish_reason": "stop",
                    "visible_output": "Answer: A",
                    "truncated": False,
                    "manifest_sha256": sha256_file(manifest_path),
                }
        ],
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": sha256_file(manifest_path),
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    benchmark = {
        "name": "gpqa_diamond",
        "scorer": "exact_choice",
        "concurrency": 1,
    }
    assert score({}, benchmark, manifest_path, generations_path, scores_path)[
        "complete"
    ]

    metadata_path = scores_path.with_suffix(".jsonl.meta.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["scoring_protocol_hash"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(RuntimeError, match="different scoring protocol"):
        score({}, benchmark, manifest_path, generations_path, scores_path)


def test_zero_pending_judge_score_audit_does_not_require_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    request = {
        "request_id": "aime_2026:x:r00",
        "benchmark": "aime_2026",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "1",
    }
    atomic_write_jsonl(manifest_path, [request])
    manifest_sha256 = sha256_file(manifest_path)
    atomic_write_jsonl(
        generations_path,
        [
            {
                "request_id": request["request_id"],
                "status": "ok",
                "finish_reason": "stop",
                "visible_output": "Exact Answer: 1",
                "truncated": False,
                "reasoning_closed": True,
                "manifest_sha256": manifest_sha256,
            }
        ],
    )
    generation_sha256 = sha256_file(generations_path)
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "output_sha256": generation_sha256,
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    atomic_write_jsonl(
        scores_path,
        [
            {
                "request_id": request["request_id"],
                "status": "ok",
                "score": True,
                "scorer": "reasoning_judge",
                "manifest_sha256": manifest_sha256,
                "judge": {
                    "model": "judge-model",
                    "reasoning_effort": "high",
                },
            }
        ],
    )
    original_score_sha256 = sha256_file(scores_path)
    scores_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "generations_sha256": generation_sha256,
                "output_sha256": original_score_sha256,
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    missing_key_env = "GLM52_TEST_MISSING_JUDGE_KEY"
    monkeypatch.delenv(missing_key_env, raising=False)
    config = {
        "judges": {
            "reasoning": {
                "api_key_env": missing_key_env,
                "base_url_default": "https://judge.invalid/v1",
                "model": "judge-model",
                "reasoning_effort": "high",
                "temperature": 1.0,
                "max_completion_tokens": 4096,
                "concurrency": 1,
                "request_timeout_seconds": 10,
                "max_attempts": 1,
            }
        }
    }
    benchmark = {
        "name": "aime_2026",
        "scorer": "reasoning_judge",
        "concurrency": 1,
    }

    result = score(
        config, benchmark, manifest_path, generations_path, scores_path
    )

    assert result["complete"] is True
    assert result["requests_attempted_this_run"] == 0
    assert result["legacy_rows_without_scoring_protocol"] == 1
    assert sha256_file(scores_path) == original_score_sha256


def test_scoring_rejects_legacy_aborted_stream_marked_ok(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    request = {
        "request_id": "gpqa:x:r00",
        "benchmark": "gpqa_diamond",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "A",
    }
    atomic_write_jsonl(manifest_path, [request])
    atomic_write_jsonl(
        generations_path,
        [
            {
                "request_id": request["request_id"],
                "status": "ok",
                "finish_reason": "abort",
                "visible_output": "",
                "truncated": True,
            }
        ],
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": sha256_file(manifest_path),
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    benchmark = {
        "name": "gpqa_diamond",
        "scorer": "exact_choice",
        "concurrency": 1,
    }

    with pytest.raises(RuntimeError, match="1 failed latest rows"):
        score({}, benchmark, manifest_path, generations_path, scores_path)

    assert not scores_path.exists()


def test_scoring_rejects_stale_generation_seal_before_writing(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    request = {
        "request_id": "gpqa:x:r00",
        "benchmark": "gpqa_diamond",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "A",
    }
    atomic_write_jsonl(manifest_path, [request])
    atomic_write_jsonl(
        generations_path,
        [
            {
                "request_id": request["request_id"],
                "status": "ok",
                "finish_reason": "stop",
                "visible_output": "Answer: A",
                "truncated": False,
                "manifest_sha256": sha256_file(manifest_path),
            }
        ],
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": sha256_file(manifest_path),
                "output_sha256": "0" * 64,
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    benchmark = {"name": "gpqa_diamond", "scorer": "exact_choice", "concurrency": 1}

    with pytest.raises(RuntimeError, match="generation metadata is stale"):
        score({}, benchmark, manifest_path, generations_path, scores_path)

    assert not scores_path.exists()
    assert not scores_path.with_suffix(".jsonl.meta.json").exists()
    assert not scores_path.with_suffix(".jsonl.generation.sqlite").exists()


def test_scoring_rejects_complete_flag_with_missing_generation(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    requests = [
        {
            "request_id": f"gpqa:{index}:r00",
            "benchmark": "gpqa_diamond",
            "example_id": str(index),
            "repeat_index": 0,
            "messages": [{"role": "user", "content": "question"}],
            "reference": "A",
        }
        for index in range(2)
    ]
    atomic_write_jsonl(manifest_path, requests)
    atomic_write_jsonl(
        generations_path,
        [{"request_id": requests[0]["request_id"], "status": "ok", "finish_reason": "stop",
          "visible_output": "Answer: A", "truncated": False}],
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps({"manifest_sha256": sha256_file(manifest_path), "complete": True}),
        encoding="utf-8",
    )
    benchmark = {"name": "gpqa_diamond", "scorer": "exact_choice", "concurrency": 1}

    with pytest.raises(RuntimeError, match="1 missing"):
        score({}, benchmark, manifest_path, generations_path, scores_path)

    assert not scores_path.exists()


def test_scoring_refuses_to_mix_changed_generation_with_existing_scores(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    request = {
        "request_id": "gpqa:x:r00",
        "benchmark": "gpqa_diamond",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "A",
    }
    atomic_write_jsonl(manifest_path, [request])
    generation = {
        "request_id": request["request_id"],
        "status": "ok",
        "finish_reason": "stop",
        "visible_output": "Answer: A",
        "truncated": False,
        "manifest_sha256": sha256_file(manifest_path),
    }
    atomic_write_jsonl(generations_path, [generation])
    generation_metadata_path = generations_path.with_suffix(".jsonl.meta.json")
    generation_metadata_path.write_text(
        json.dumps({"manifest_sha256": sha256_file(manifest_path), "complete": True}),
        encoding="utf-8",
    )
    benchmark = {"name": "gpqa_diamond", "scorer": "exact_choice", "concurrency": 1}
    assert score({}, benchmark, manifest_path, generations_path, scores_path)["complete"]

    changed = {**generation, "visible_output": "Answer: B"}
    atomic_write_jsonl(generations_path, [generation, changed])
    generation_metadata_path.write_text(
        json.dumps(
            {
                "manifest_sha256": sha256_file(manifest_path),
                "output_sha256": sha256_file(generations_path),
                "complete": True,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="different generation bytes"):
        score({}, benchmark, manifest_path, generations_path, scores_path)


def test_scoring_rejects_duplicate_manifest_ids(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    request = {
        "request_id": "gpqa:x:r00",
        "benchmark": "gpqa_diamond",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "A",
    }
    atomic_write_jsonl(manifest_path, [request, request])
    atomic_write_jsonl(
        generations_path,
        [{"request_id": request["request_id"], "status": "ok", "finish_reason": "stop",
          "visible_output": "Answer: A", "truncated": False}],
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps({"manifest_sha256": sha256_file(manifest_path), "complete": True}),
        encoding="utf-8",
    )
    benchmark = {"name": "gpqa_diamond", "scorer": "exact_choice", "concurrency": 1}

    with pytest.raises(RuntimeError, match="duplicate request IDs"):
        score({}, benchmark, manifest_path, generations_path, scores_path)


def test_scoring_rejects_unproven_or_unknown_existing_score_rows(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    request = {
        "request_id": "gpqa:x:r00",
        "benchmark": "gpqa_diamond",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "A",
    }
    atomic_write_jsonl(manifest_path, [request])
    atomic_write_jsonl(
        generations_path,
        [
            {
                "request_id": request["request_id"],
                "status": "ok",
                "finish_reason": "stop",
                "visible_output": "Answer: A",
                "truncated": False,
                "manifest_sha256": sha256_file(manifest_path),
            }
        ],
    )
    manifest_sha256 = sha256_file(manifest_path)
    generation_sha256 = sha256_file(generations_path)
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "output_sha256": generation_sha256,
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    atomic_write_jsonl(
        scores_path,
        [{"request_id": "gpqa:unknown:r00", "status": "ok", "score": True}],
    )
    benchmark = {"name": "gpqa_diamond", "scorer": "exact_choice", "concurrency": 1}

    with pytest.raises(RuntimeError, match="lack metadata"):
        score({}, benchmark, manifest_path, generations_path, scores_path)

    scores_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "generations_sha256": generation_sha256,
                "complete": False,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="1 unknown IDs"):
        score({}, benchmark, manifest_path, generations_path, scores_path)

    atomic_write_jsonl(
        scores_path,
        [{"request_id": request["request_id"], "status": "ok", "score": True}],
    )
    with pytest.raises(RuntimeError, match="1 manifest-hash mismatches"):
        _validated_score_status(scores_path, manifest_path, manifest_sha256)


def test_bounded_sampler_never_exceeds_concurrency() -> None:
    class FakeSampler:
        def __init__(self) -> None:
            self.active = 0
            self.maximum = 0
            self.lock = threading.Lock()

        def sample(self, request):
            with self.lock:
                self.active += 1
                self.maximum = max(self.maximum, self.active)
            time.sleep(0.01)
            with self.lock:
                self.active -= 1
            return request

    sampler = FakeSampler()
    requests = iter({"request_id": str(index)} for index in range(12))
    results = list(_bounded_results(sampler, requests, concurrency=3))
    assert len(results) == 12
    assert sampler.maximum == 3


def test_completed_generation_seal_prevents_silent_reseal(tmp_path: Path) -> None:
    output_path = tmp_path / "generations.jsonl"
    output_path.write_text('{"request_id":"x"}\n', encoding="utf-8")
    metadata = {"complete": True, "output_sha256": sha256_file(output_path)}
    _validate_previous_output_seal(metadata, output_path)

    output_path.write_text('{"request_id":"changed"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="sealed generation artifact has changed"):
        _validate_previous_output_seal(metadata, output_path)

    # An in-progress artifact has no seal and is expected to grow. Once even a
    # partial/error run has a seal, changed bytes must still be rejected.
    _validate_previous_output_seal({"complete": False}, output_path)
    with pytest.raises(RuntimeError, match="sealed generation artifact has changed"):
        _validate_previous_output_seal({**metadata, "complete": False}, output_path)


def test_truncate_incomplete_jsonl_tail_discards_only_unterminated_fragment(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "generations.jsonl"
    durable = b'{"request_id":"complete","status":"ok"}\n'
    partial = b'{"request_id":"interrupted"'
    output_path.write_bytes(durable + partial)

    assert truncate_incomplete_jsonl_tail(output_path) == len(partial)
    assert output_path.read_bytes() == durable
    assert truncate_incomplete_jsonl_tail(output_path) == 0

    malformed_durable = b'{"request_id":\n'
    output_path.write_bytes(durable + malformed_durable)
    assert truncate_incomplete_jsonl_tail(output_path) == 0
    with pytest.raises(ValueError, match="invalid JSONL"):
        _read_resumable_status(output_path)


def test_resumable_status_downgrades_legacy_incomplete_streams(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "generations.jsonl"
    atomic_write_jsonl(
        output_path,
        [
            {"request_id": "stop", "status": "ok", "finish_reason": "stop"},
            {"request_id": "length", "status": "ok", "finish_reason": "length"},
            {"request_id": "abort", "status": "ok", "finish_reason": "abort"},
            {"request_id": "missing", "status": "ok", "finish_reason": None},
            {"request_id": "legacy", "status": "ok"},
            {"request_id": "retried", "status": "ok", "finish_reason": "abort"},
            {"request_id": "retried", "status": "ok", "finish_reason": "stop"},
        ],
    )

    assert _read_resumable_status(output_path) == {
        "stop": "ok",
        "length": "ok",
        "abort": "error",
        "missing": "error",
        "legacy": "error",
        "retried": "ok",
    }


def test_resumable_generation_status_requires_exact_manifest_lineage(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "generations.jsonl"
    manifest_sha256 = "a" * 64
    valid = {
        "request_id": "known",
        "status": "ok",
        "finish_reason": "stop",
        "manifest_sha256": manifest_sha256,
    }
    atomic_write_jsonl(output_path, [valid])
    assert _read_resumable_status(
        output_path,
        expected_request_ids={"known"},
        expected_manifest_sha256=manifest_sha256,
    ) == {"known": "ok"}

    atomic_write_jsonl(
        output_path,
        [valid, {**valid, "request_id": "foreign"}],
    )
    with pytest.raises(RuntimeError, match="1 unknown IDs"):
        _read_resumable_status(
            output_path,
            expected_request_ids={"known"},
            expected_manifest_sha256=manifest_sha256,
        )

    atomic_write_jsonl(
        output_path,
        [{**valid, "manifest_sha256": "b" * 64}],
    )
    with pytest.raises(RuntimeError, match="1 manifest-hash mismatches"):
        _read_resumable_status(
            output_path,
            expected_request_ids={"known"},
            expected_manifest_sha256=manifest_sha256,
        )

    row_without_status = dict(valid)
    row_without_status.pop("status")
    atomic_write_jsonl(output_path, [row_without_status])
    with pytest.raises(RuntimeError, match="has no string status"):
        _read_resumable_status(
            output_path,
            expected_request_ids={"known"},
            expected_manifest_sha256=manifest_sha256,
        )


def test_routed_generation_provenance_is_required_for_resumability(
    tmp_path: Path,
) -> None:
    model = {
        "served_model": "z-ai/glm-5.2",
        "request_extra_body": {
            "provider": {
                "only": ["z-ai"],
                "allow_fallbacks": False,
                "quantizations": ["fp8"],
            }
        },
        "routing_provenance": {
            "expected_provider": "z-ai",
            "provider_aliases": ["Z.AI"],
            "expected_quantization": "fp8",
        },
    }
    protocol = generation_routing_protocol(model)
    assert protocol is not None
    protocol_hash = stable_hash(protocol)
    output_path = tmp_path / "generations.jsonl"
    row = {
        "request_id": "known",
        "status": "ok",
        "finish_reason": "stop",
        "routing_provenance": {
            "requested_model": "z-ai/glm-5.2",
            "response_model": "z-ai/glm-5.2",
            "response_provider": "Z.AI",
            "provider_preferences": protocol["provider_preferences"],
            "protocol_sha256": protocol_hash,
            "validated": True,
        },
    }
    atomic_write_jsonl(output_path, [row])
    metadata = {
        "routing_provenance": {
            "protocol": protocol,
            "sha256": protocol_hash,
            "status": "complete",
            "validated_successful_rows": 1,
            "response_models": ["z-ai/glm-5.2"],
            "response_providers": ["Z.AI"],
        }
    }
    assert _read_resumable_status(
        output_path, expected_routing_protocol=protocol
    ) == {"known": "ok"}
    assert validate_generation_routing_metadata(
        output_path, metadata, expected_protocol=protocol
    ) == metadata["routing_provenance"]

    row["routing_provenance"]["response_provider"] = "Other"
    atomic_write_jsonl(output_path, [row])
    with pytest.raises(RoutingProvenanceError, match="unexpected provider"):
        _read_resumable_status(output_path, expected_routing_protocol=protocol)
    with pytest.raises(RoutingProvenanceError, match="unexpected provider"):
        validate_generation_routing_metadata(
            output_path, metadata, expected_protocol=protocol
        )


def test_reuse_manifests_preserves_frozen_request_bytes_and_is_resumable(
    tmp_path: Path,
) -> None:
    source = tmp_path / "self"
    control = tmp_path / "control"
    manifest = source / "gpqa_diamond" / "manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    row = {
        "schema_version": 1,
        "request_id": "gpqa_diamond:x:r00",
        "benchmark": "gpqa_diamond",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "A",
        "generation": {
            "temperature": 1.0,
            "top_p": 0.95,
            "max_completion_tokens": 28000,
            "seed": 123,
            "reasoning_effort": "high",
            "enable_thinking": True,
        },
    }
    atomic_write_jsonl(manifest, [row])
    metadata_path = manifest.with_suffix(".jsonl.meta.json")
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark": "gpqa_diamond",
                "requests": 1,
                "manifest_sha256": sha256_file(manifest),
            }
        ),
        encoding="utf-8",
    )
    config = {
        "suite": {
            "name": "control",
            "role": "control",
            "required_benchmarks": ["gpqa_diamond"],
            "matched_benchmarks": ["gpqa_diamond"],
        },
        "model": {
            "served_model": "z-ai/glm-5.2",
            "reasoning_effort": "high",
            "enable_thinking": True,
            "request_extra_body": {
                "provider": {
                    "only": ["z-ai"],
                    "allow_fallbacks": False,
                    "quantizations": ["fp8"],
                }
            },
            "routing_provenance": {
                "expected_provider": "z-ai",
                "expected_quantization": "fp8",
            },
        },
        "benchmarks": {
            "gpqa_diamond": {
                "temperature": 1.0,
                "top_p": 0.95,
                "max_completion_tokens": 28000,
            }
        },
    }

    first = reuse_manifests(config, source, control)
    destination = control / "gpqa_diamond" / "manifest.jsonl"
    assert destination.read_bytes() == manifest.read_bytes()
    assert first["manifests"]["gpqa_diamond"]["manifest_sha256"] == sha256_file(
        manifest
    )
    destination_metadata = json.loads(
        destination.with_suffix(".jsonl.meta.json").read_text()
    )
    assert destination_metadata["reused_from"]["manifest_sha256"] == sha256_file(
        manifest
    )
    assert destination_metadata["control_routing_protocol_hash"] == stable_hash(
        destination_metadata["control_routing_protocol"]
    )
    assert reuse_manifests(config, source, control)["benchmarks"] == [
        "gpqa_diamond"
    ]

def test_pilot_gate_records_quality_without_gating_on_it(tmp_path: Path) -> None:
    manifest = []
    generations = []
    for index in range(3):
        request_id = f"aime_2026:{index}:r00"
        manifest.append(
            {
                "request_id": request_id,
                "reference": str(index),
                "generation": {"max_completion_tokens": 100},
            }
        )
        generations.append(
            {
                "request_id": request_id,
                "status": "ok",
                "visible_output": "Exact Answer: 999",
                "truncated": index == 2,
                "finish_reason": "length" if index == 2 else "stop",
                "reasoning_closed": index != 2,
                "tokens": {"completion": 100 if index == 2 else 10},
            }
        )
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    pilot_path = tmp_path / "pilot.json"
    atomic_write_jsonl(manifest_path, manifest)
    atomic_write_jsonl(generations_path, generations)

    result = validate_pilot(
        manifest_path,
        generations_path,
        pilot_path,
        requests=3,
        max_truncations=1,
    )

    assert result["passed"] is True
    assert result["completion_cap_hits"] == 1
    assert result["diagnostic_exact_answer"]["correct"] == 0
    assert (
        result["diagnostic_exact_answer"][
            "accuracy_all_requests_truncation_is_incorrect"
        ]
        == 0
    )
    assert result["diagnostic_exact_answer"]["truncated_scored_incorrect"] is True
    assert result["diagnostic_exact_answer"]["used_for_gate"] is False
    assert pilot_path.is_file()


def test_pilot_gate_rejects_excess_context_failures(tmp_path: Path) -> None:
    manifest = []
    generations = []
    for index in range(2):
        request_id = f"aime_2026:{index}:r00"
        manifest.append(
            {
                "request_id": request_id,
                "reference": str(index),
                "generation": {"max_completion_tokens": 100},
            }
        )
        generations.append(
            {
                "request_id": request_id,
                "status": "ok",
                "visible_output": "",
                "truncated": True,
                "finish_reason": "length",
                "reasoning_closed": False,
                "tokens": {"completion": 100},
            }
        )
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    atomic_write_jsonl(manifest_path, manifest)
    atomic_write_jsonl(generations_path, generations)

    result = validate_pilot(
        manifest_path,
        generations_path,
        tmp_path / "pilot.json",
        requests=2,
        max_truncations=1,
    )

    assert result["passed"] is False
    assert result["truncated"] == 2


def test_progress_groups_out_of_order_completions_by_request_repeat(
    tmp_path: Path,
) -> None:
    manifest = []
    for repeat in range(2):
        for example in range(2):
            manifest.append(
                {
                    "request_id": f"aime_2026:{example}:r{repeat:02d}",
                    "benchmark": "aime_2026",
                    "example_id": str(example),
                    "repeat_index": repeat,
                    "reference": str(example),
                    "generation": {"max_completion_tokens": 100},
                }
            )
    # A later-repeat request closes before the long final request from repeat 0.
    generations = [
        {
            "request_id": "aime_2026:0:r00",
            "status": "ok",
            "visible_output": "Exact Answer: 0",
            "finish_reason": "stop",
            "truncated": False,
            "reasoning_closed": True,
            "tokens": {"completion": 10},
        },
        {
            "request_id": "aime_2026:0:r01",
            "status": "ok",
            "visible_output": "Exact Answer: 0",
            "finish_reason": "stop",
            "truncated": False,
            "reasoning_closed": True,
            "tokens": {"completion": 12},
        },
        {
            "request_id": "aime_2026:1:r00",
            "status": "ok",
            "visible_output": "",
            "finish_reason": "length",
            "truncated": True,
            "reasoning_closed": False,
            "tokens": {"completion": 100},
        },
    ]
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    atomic_write_jsonl(manifest_path, manifest)
    atomic_write_jsonl(generations_path, generations)

    result = build_progress(
        {"name": "aime_2026", "scorer": "reasoning_judge"},
        manifest_path,
        generations_path,
    )

    assert result["repeats"]["0"]["successful"] == 2
    assert result["repeats"]["0"]["truncated"] == 1
    assert result["repeats"]["0"]["local_diagnostic"]["correct"] == 1
    assert result["repeats"]["1"]["successful"] == 1
    assert result["repeats"]["1"]["missing"] == 1
    assert result["overall"]["complete"] is False


def test_progress_does_not_invent_local_metric_for_hle_cap_hits(
    tmp_path: Path,
) -> None:
    manifest = [
        {
            "request_id": "hle:0:r00",
            "benchmark": "hle",
            "example_id": "0",
            "repeat_index": 0,
            "reference": "answer",
            "generation": {"max_completion_tokens": 100},
        }
    ]
    generations = [
        {
            "request_id": "hle:0:r00",
            "status": "ok",
            "visible_output": "",
            "finish_reason": "length",
            "truncated": True,
            "reasoning_closed": False,
            "tokens": {"completion": 100},
        }
    ]
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    atomic_write_jsonl(manifest_path, manifest)
    atomic_write_jsonl(generations_path, generations)

    result = build_progress(
        {"name": "hle", "scorer": "hle_judge"},
        manifest_path,
        generations_path,
    )

    assert result["overall"]["completion_cap_hits"] == 1
    assert result["overall"]["local_diagnostic"] is None


def test_progress_ignores_only_an_inflight_unterminated_final_row(
    tmp_path: Path,
) -> None:
    manifest = [
        {
            "request_id": "gpqa_diamond:0:r00",
            "benchmark": "gpqa_diamond",
            "example_id": "0",
            "repeat_index": 0,
            "reference": "A",
            "generation": {"max_completion_tokens": 100},
        },
        {
            "request_id": "gpqa_diamond:1:r00",
            "benchmark": "gpqa_diamond",
            "example_id": "1",
            "repeat_index": 0,
            "reference": "B",
            "generation": {"max_completion_tokens": 100},
        },
    ]
    complete_generation = {
        "request_id": "gpqa_diamond:0:r00",
        "status": "ok",
        "visible_output": "Answer: A",
        "finish_reason": "stop",
        "truncated": False,
        "reasoning_closed": True,
        "tokens": {"completion": 10},
    }
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    atomic_write_jsonl(manifest_path, manifest)
    generations_path.write_bytes(
        (json.dumps(complete_generation) + "\n").encode() + b'{"request_id":"inflight'
    )

    result = build_progress(
        {"name": "gpqa_diamond", "scorer": "exact_choice"},
        manifest_path,
        generations_path,
    )

    assert result["artifact_lines"] == 1
    assert result["overall"]["successful"] == 1
    assert result["overall"]["missing"] == 1


def test_openai_compatible_streaming_sampler() -> None:
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            received.update(json.loads(self.rfile.read(length)))
            chunks = [
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "fake",
                    "choices": [{"index": 0, "delta": {"content": "reason"}, "finish_reason": None}],
                },
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "fake",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "ing</think>Answer: B"},
                            "finish_reason": "stop",
                        }
                    ],
                },
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "fake",
                    "choices": [],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                },
            ]
            payload = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            body = payload.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError:
        pytest.skip("the execution sandbox forbids loopback sockets")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        sampler = OpenAICompatibleSampler(
            {
                "served_model": "fake",
                "api_key_default": "test",
                "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "request_timeout_seconds": 10,
                "max_attempts": 1,
            },
            lambda text: len(text.split()),
        )
        result = sampler.sample(
            {
                "request_id": "gpqa:x:r00",
                "benchmark": "gpqa_diamond",
                "example_id": "x",
                "repeat_index": 0,
                "messages": [{"role": "user", "content": "q"}],
                "prompt_tokens_preflight": 11,
                "generation": {
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "max_completion_tokens": 100,
                    "seed": 42,
                    "reasoning_effort": "max",
                    "enable_thinking": True,
                },
            }
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert result["status"] == "ok"
    assert result["visible_output"] == "Answer: B"
    assert result["reasoning_output"] == "reasoning"
    assert result["tokens"]["completion"] == 7
    assert received["seed"] == 42
    assert received["chat_template_kwargs"] == {
        "reasoning_effort": "max",
        "enable_thinking": True,
    }
    assert "provider" not in received
    assert "reasoning" not in received


def test_control_sampler_forwards_provider_body_and_validates_provenance() -> None:
    calls: list[dict] = []

    class Chunk:
        def __init__(self, payload: dict, choices: list, usage=None):
            self.payload = payload
            self.choices = choices
            self.usage = usage

        def model_dump(self, mode="json"):
            assert mode == "json"
            return self.payload

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            choice = SimpleNamespace(
                finish_reason="stop",
                delta=SimpleNamespace(
                    content="reasoning</think>Answer: A", reasoning_content=None
                ),
            )
            return iter(
                [
                    Chunk(
                        {
                            "id": "gen-control",
                            "model": "z-ai/glm-5.2",
                            "provider": "Z.AI",
                            "openrouter_metadata": {
                                "endpoints": {
                                    "available": [
                                        {
                                            "model": "z-ai/glm-5.2",
                                            "provider": "Z.AI",
                                            "selected": True,
                                        }
                                    ]
                                }
                            },
                        },
                        [choice],
                        {
                            "prompt_tokens": 11,
                            "completion_tokens": 7,
                            "total_tokens": 18,
                            "cost": 0.001,
                        },
                    )
                ]
            )

    model_config = {
        "served_model": "z-ai/glm-5.2",
        "api_key_default": "test",
        "base_url": "http://127.0.0.1:1/v1",
        "request_timeout_seconds": 10,
        "max_attempts": 1,
        "send_chat_template_kwargs": False,
        "request_extra_body": {
            "reasoning": {"effort": "high"},
            "provider": {
                "only": ["z-ai"],
                "order": ["z-ai"],
                "allow_fallbacks": False,
                "quantizations": ["fp8"],
                "require_parameters": True,
            },
        },
        "routing_provenance": {
            "expected_model": "z-ai/glm-5.2",
            "expected_provider": "z-ai",
            "provider_aliases": ["Z.AI"],
            "expected_quantization": "fp8",
        },
    }
    sampler = OpenAICompatibleSampler(model_config, lambda text: len(text.split()))
    sampler.client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    result = sampler.sample(
        {
            "request_id": "gpqa:x:r00",
            "benchmark": "gpqa_diamond",
            "example_id": "x",
            "repeat_index": 0,
            "messages": [{"role": "user", "content": "q"}],
            "prompt_tokens_preflight": 11,
            "generation": {
                "temperature": 1.0,
                "top_p": 0.95,
                "max_completion_tokens": 100,
                "seed": 42,
                "reasoning_effort": "high",
                "enable_thinking": True,
            },
        }
    )

    assert result["status"] == "ok"
    assert result["routing_provenance"]["validated"] is True
    assert result["routing_provenance"]["response_model"] == "z-ai/glm-5.2"
    assert result["routing_provenance"]["response_provider"] == "Z.AI"
    assert calls[0]["extra_body"] == model_config["request_extra_body"]
    assert "chat_template_kwargs" not in calls[0]["extra_body"]
    provider = calls[0]["extra_body"]["provider"]
    assert provider["only"] == ["z-ai"]
    assert provider["allow_fallbacks"] is False
    assert provider["quantizations"] == ["fp8"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("allow_fallbacks", True, "fallbacks must be disabled"),
        ("quantizations", ["int4"], "expected quantization"),
        ("only", ["other"], "expected control provider"),
    ],
)
def test_control_routing_protocol_rejects_unmatched_provider_preferences(
    field: str, value, message: str
) -> None:
    model = {
        "served_model": "z-ai/glm-5.2",
        "request_extra_body": {
            "provider": {
                "only": ["z-ai"],
                "allow_fallbacks": False,
                "quantizations": ["fp8"],
            }
        },
        "routing_provenance": {
            "expected_provider": "z-ai",
            "expected_quantization": "fp8",
        },
    }
    model["request_extra_body"]["provider"][field] = value
    with pytest.raises(RoutingProvenanceError, match=message):
        generation_routing_protocol(model)


@pytest.mark.parametrize("incomplete_reason", [None, "abort"])
def test_streaming_sampler_retries_incomplete_final_reason(
    monkeypatch: pytest.MonkeyPatch, incomplete_reason: str | None
) -> None:
    class FakeCompletions:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                content = "partial reasoning"
                finish_reason = incomplete_reason
            else:
                content = "complete reasoning</think>Answer: C"
                finish_reason = "stop"
            return iter(
                [
                    SimpleNamespace(
                        usage=None,
                        choices=[
                            SimpleNamespace(
                                finish_reason=finish_reason,
                                delta=SimpleNamespace(
                                    content=content, reasoning_content=None
                                ),
                            )
                        ],
                    )
                ]
            )

    sampler = OpenAICompatibleSampler(
        {
            "served_model": "fake",
            "api_key_default": "test",
            "base_url": "http://127.0.0.1:1/v1",
            "request_timeout_seconds": 10,
            "max_attempts": 2,
        },
        lambda text: len(text.split()),
    )
    completions = FakeCompletions()
    sampler.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    monkeypatch.setattr("evaluation.glm52_eval.sampler.time.sleep", lambda _delay: None)

    result = sampler.sample(
        {
            "request_id": "gpqa:x:r00",
            "benchmark": "gpqa_diamond",
            "example_id": "x",
            "repeat_index": 0,
            "messages": [{"role": "user", "content": "q"}],
            "prompt_tokens_preflight": 11,
            "generation": {
                "temperature": 1.0,
                "top_p": 0.95,
                "max_completion_tokens": 100,
                "seed": 42,
                "reasoning_effort": "high",
                "enable_thinking": True,
            },
        }
    )

    assert completions.calls == 2
    assert result["status"] == "ok"
    assert result["attempts"] == 2
    assert result["finish_reason"] == "stop"
    assert result["visible_output"] == "Answer: C"


def test_mean_at_10_report(tmp_path: Path) -> None:
    manifest = []
    generations = []
    scores = []
    for example_id, correct in (("a", True), ("b", False)):
        for repeat in range(10):
            capped = example_id == "b" and repeat == 0
            request_id = f"gpqa_diamond:{example_id}:r{repeat:02d}"
            manifest.append(
                {
                    "request_id": request_id,
                    "benchmark": "gpqa_diamond",
                    "example_id": example_id,
                    "repeat_index": repeat,
                    "messages": [{"role": "user", "content": "q"}],
                    "reference": "A",
                    "metadata": {},
                    "prompt_tokens_preflight": 11,
                    "generation": {
                        "max_completion_tokens": 27000
                        if repeat == 0
                        else 28000
                    },
                }
            )
            generations.append(
                {
                    "request_id": request_id,
                    "status": "ok",
                    "visible_output": "Answer: A",
                    "reasoning_output": "",
                    "truncated": capped,
                    "reasoning_closed": not capped,
                    "finish_reason": "length" if capped else "stop",
                    "tokens": {"prompt": 10, "completion": 5},
                    "timing": {
                        "ttft_seconds": 0.1,
                        "wall_output_tokens_per_second": 5.0,
                        "stream_decode_tokens_per_second": 6.0,
                    },
                    "started_epoch": 1.0,
                    "ended_epoch": 3.0,
                }
            )
            scores.append(
                {
                    "request_id": request_id,
                    "example_id": example_id,
                    "repeat_index": repeat,
                    "status": "ok",
                    "score": correct,
                    "grade": "correct" if correct else "incorrect",
                    "extracted_answer": "A",
                }
            )
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    atomic_write_jsonl(manifest_path, manifest)
    atomic_write_jsonl(generations_path, generations)
    atomic_write_jsonl(scores_path, scores)
    manifest_sha256 = sha256_file(manifest_path)
    manifest_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "benchmark": "gpqa_diamond",
                "manifest_sha256": manifest_sha256,
                "requests": len(manifest),
            }
        ),
        encoding="utf-8",
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "output_sha256": sha256_file(generations_path),
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    scores_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "generations_sha256": sha256_file(generations_path),
                "output_sha256": sha256_file(scores_path),
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    config = {
        "model": {
            "context_length": 32768,
            "safety_margin_tokens": 512,
            "reasoning_effort": "max",
            "enable_thinking": True,
        }
    }
    spec = {
        "name": "gpqa_diamond",
        "metric": "mean_at_10",
        "temperature": 1.0,
        "top_p": 0.95,
        "concurrency": 8,
        "max_completion_tokens": 28000,
    }
    summary = build_report(
        config, spec, manifest_path, generations_path, scores_path, tmp_path / "report"
    )
    assert summary["quality"]["score"] == 0.5
    assert summary["quality"]["majority_at_10"] == 0.5
    assert summary["quality"]["completion_cap_strata"] == {
        "cap_hit": {"responses": 1, "correct": 0, "accuracy": 0.0},
        "not_cap_hit": {
            "responses": 19,
            "correct": 10,
            "accuracy": pytest.approx(10 / 19),
        },
    }
    assert summary["performance"]["finish_reason_counts"] == {
        "length": 1,
        "stop": 19,
    }
    assert summary["performance"]["completion_cap_hit_requests"] == 1
    assert summary["performance"]["completion_tokens_per_request_p50"] == 5
    assert summary["protocol"]["prompt_tokens_preflight"] == {
        "min": 11,
        "p50": 11.0,
        "p95": 11.0,
        "max": 11,
    }
    assert summary["protocol"]["request_max_completion_tokens"] == {
        "min": 27000,
        "p50": 28000.0,
        "p95": 28000.0,
        "max": 28000,
    }
    assert summary["protocol"][
        "requests_below_configured_max_completion_tokens"
    ] == 2
    assert (tmp_path / "report" / "report.html").exists()


def test_control_score_and_report_preserve_routing_provenance(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    request = {
        "request_id": "gpqa_diamond:x:r00",
        "benchmark": "gpqa_diamond",
        "example_id": "x",
        "repeat_index": 0,
        "messages": [{"role": "user", "content": "question"}],
        "reference": "A",
        "prompt_tokens_preflight": 10,
        "generation": {"max_completion_tokens": 100},
    }
    atomic_write_jsonl(manifest_path, [request])
    manifest_sha256 = sha256_file(manifest_path)
    manifest_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "benchmark": "gpqa_diamond",
                "requests": 1,
                "manifest_sha256": manifest_sha256,
            }
        ),
        encoding="utf-8",
    )
    model = {
        "served_model": "z-ai/glm-5.2",
        "context_length": 32768,
        "safety_margin_tokens": 512,
        "reasoning_effort": "high",
        "enable_thinking": True,
        "request_extra_body": {
            "provider": {
                "only": ["z-ai"],
                "allow_fallbacks": False,
                "quantizations": ["fp8"],
            }
        },
        "routing_provenance": {
            "expected_provider": "z-ai",
            "provider_aliases": ["Z.AI"],
            "expected_quantization": "fp8",
        },
    }
    protocol = generation_routing_protocol(model)
    assert protocol is not None
    protocol_hash = stable_hash(protocol)
    manifest_metadata = json.loads(
        manifest_path.with_suffix(".jsonl.meta.json").read_text()
    )
    manifest_metadata["control_routing_protocol"] = protocol
    manifest_metadata["control_routing_protocol_hash"] = protocol_hash
    manifest_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(manifest_metadata), encoding="utf-8"
    )
    atomic_write_jsonl(
        generations_path,
        [
            {
                "request_id": request["request_id"],
                "status": "ok",
                "finish_reason": "stop",
                "visible_output": "Answer: A",
                "reasoning_output": "work",
                "reasoning_closed": True,
                "truncated": False,
                "manifest_sha256": manifest_sha256,
                "started_epoch": 1.0,
                "ended_epoch": 2.0,
                "run_id": "run",
                "configured_concurrency": 1,
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "cost": 0.001,
                },
                "tokens": {
                    "prompt": 10,
                    "completion": 5,
                    "reasoning_estimate": 1,
                    "visible_estimate": 2,
                },
                "timing": {"total_seconds": 1.0, "ttft_seconds": 0.1},
                "generation": {"max_completion_tokens": 100},
                "routing_provenance": {
                    "requested_model": "z-ai/glm-5.2",
                    "response_model": "z-ai/glm-5.2",
                    "response_provider": "Z.AI",
                    "provider_preferences": protocol["provider_preferences"],
                    "protocol_sha256": protocol_hash,
                    "validated": True,
                },
            }
        ],
    )
    generation_sha256 = sha256_file(generations_path)
    routing_record = {
        "protocol": protocol,
        "sha256": protocol_hash,
        "status": "complete",
        "validated_successful_rows": 1,
        "response_models": ["z-ai/glm-5.2"],
        "response_providers": ["Z.AI"],
    }
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "benchmark": "gpqa_diamond",
                "manifest_sha256": manifest_sha256,
                "output_sha256": generation_sha256,
                "complete": True,
                "routing_provenance": routing_record,
            }
        ),
        encoding="utf-8",
    )
    config = {"model": model, "judges": {}}
    spec = {
        "name": "gpqa_diamond",
        "scorer": "exact_choice",
        "concurrency": 1,
        "metric": "acc_at_1",
        "temperature": 1.0,
        "top_p": 0.95,
        "max_completion_tokens": 100,
    }

    score_metadata = score(
        config, spec, manifest_path, generations_path, scores_path
    )
    assert score_metadata["generation_routing_protocol_hash"] == protocol_hash
    assert score_metadata["generation_routing_provenance"] == routing_record
    score_row = json.loads(scores_path.read_text())
    assert score_row["generation_routing_protocol_hash"] == protocol_hash
    summary = build_report(
        config,
        spec,
        manifest_path,
        generations_path,
        scores_path,
        tmp_path / "control-report",
    )
    assert summary["generation_routing_provenance"] == routing_record
    assert summary["performance"]["reported_generation_cost_usd"] == 0.001
    assert summary["performance"]["generation_cost_is_lower_bound"] is False


def test_report_refuses_incomplete_scores_before_creating_output(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    scores_path = tmp_path / "scores.jsonl"
    output_dir = tmp_path / "report"
    request_id = "gpqa_diamond:x:r00"
    atomic_write_jsonl(
        manifest_path,
        [
            {
                "request_id": request_id,
                "benchmark": "gpqa_diamond",
                "example_id": "x",
                "repeat_index": 0,
                "messages": [{"role": "user", "content": "q"}],
                "reference": "A",
            }
        ],
    )
    atomic_write_jsonl(
        generations_path,
        [{"request_id": request_id, "status": "ok", "visible_output": "Answer: A"}],
    )
    atomic_write_jsonl(
        scores_path,
        [{"request_id": request_id, "status": "ok", "score": True}],
    )
    manifest_sha256 = sha256_file(manifest_path)
    manifest_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "benchmark": "gpqa_diamond",
                "manifest_sha256": manifest_sha256,
                "requests": 1,
            }
        ),
        encoding="utf-8",
    )
    generations_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "output_sha256": sha256_file(generations_path),
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    scores_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "generations_sha256": sha256_file(generations_path),
                "output_sha256": sha256_file(scores_path),
                "complete": False,
            }
        ),
        encoding="utf-8",
    )
    config = {
        "model": {
            "context_length": 32768,
            "safety_margin_tokens": 512,
            "reasoning_effort": "high",
            "enable_thinking": True,
        }
    }
    spec = {
        "name": "gpqa_diamond",
        "metric": "acc_at_1",
        "temperature": 1.0,
        "top_p": 0.95,
        "concurrency": 1,
        "max_completion_tokens": 28000,
    }

    with pytest.raises(RuntimeError, match="artifact is incomplete"):
        build_report(
            config,
            spec,
            manifest_path,
            generations_path,
            scores_path,
            output_dir,
        )

    assert not output_dir.exists()

    scores_path.with_suffix(".jsonl.meta.json").write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "generations_sha256": "0" * 64,
                "output_sha256": sha256_file(scores_path),
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="different generation file"):
        build_report(
            config,
            spec,
            manifest_path,
            generations_path,
            scores_path,
            output_dir,
        )

    assert not output_dir.exists()


def test_campaign_report_aggregates_and_verifies_artifacts(tmp_path: Path) -> None:
    from evaluation.glm52_eval.io import sha256_file, stable_hash

    benchmark_names = ["aime_2026", "gpqa_diamond"]
    config = {
        "model": {
            "served_model": "GLM-5.2-AWQ-INT4",
            "context_length": 32768,
            "safety_margin_tokens": 512,
            "reasoning_effort": "high",
            "enable_thinking": True,
        },
        "judges": {"reasoning": {"model": "deepseek/deepseek-v4-pro"}},
        "benchmarks": {
            "aime_2026": {
                "scorer": "reasoning_judge",
                "temperature": 1.0,
                "top_p": 0.95,
                "max_completion_tokens": 28000,
            },
            "gpqa_diamond": {
                "scorer": "exact_choice",
                "temperature": 1.0,
                "top_p": 0.95,
                "max_completion_tokens": 28000,
            },
        },
    }
    for index, name in enumerate(benchmark_names):
        root = tmp_path / name
        root.mkdir()
        scoring_protocol = (
            {
                "schema_version": 1,
                "scorer": "reasoning_judge",
                "grader": {"name": "hle_strict_json_v1"},
                "judge": {"model": "deepseek/deepseek-v4-pro"},
            }
            if name == "aime_2026"
            else {
                "schema_version": 1,
                "scorer": "exact_choice",
                "grader": {"name": "exact_choice_v1"},
            }
        )
        scoring_protocol_hash = stable_hash(scoring_protocol)
        artifacts = {}
        artifact_paths = {}
        for artifact_name in ("manifest", "generations", "scores"):
            artifact_path = root / f"{artifact_name}.jsonl"
            artifact_path.write_text(f"{name}-{artifact_name}\n", encoding="utf-8")
            artifact_paths[artifact_name] = artifact_path
            artifacts[artifact_name] = {
                "path": str(artifact_path),
                "sha256": sha256_file(artifact_path),
            }

        metadata_payloads = {
            "manifest": {
                "benchmark": name,
                "requests": 100,
                "manifest_sha256": artifacts["manifest"]["sha256"],
            },
            "generations": {
                "benchmark": name,
                "complete": True,
                "scope_complete": True,
                "requests_in_manifest": 100,
                "successful_total": 100,
                "errors_total": 0,
                "manifest_sha256": artifacts["manifest"]["sha256"],
                "output_sha256": artifacts["generations"]["sha256"],
            },
            "scores": {
                "benchmark": name,
                "complete": True,
                "requests_in_manifest": 100,
                "successful_total": 100,
                "errors_total": 0,
                "manifest_sha256": artifacts["manifest"]["sha256"],
                "generations_sha256": artifacts["generations"]["sha256"],
                "output_sha256": artifacts["scores"]["sha256"],
                "scoring_protocol": scoring_protocol,
                "scoring_protocol_hash": scoring_protocol_hash,
            },
        }
        for artifact_name, artifact_path in artifact_paths.items():
            metadata_path = artifact_path.with_suffix(".jsonl.meta.json")
            metadata_path.write_text(
                json.dumps(metadata_payloads[artifact_name]),
                encoding="utf-8",
            )
            artifacts[f"{artifact_name}_metadata"] = {
                "path": str(metadata_path),
                "sha256": sha256_file(metadata_path),
            }
        report_dir = root / "report"
        report_dir.mkdir()
        score = 0.8 + index * 0.1
        reference = 1.0
        summary = {
            "schema_version": 1,
            "benchmark": name,
            "quality": {
                "metric": "mean_at_10",
                "score": score,
                "correct": int(score * 100),
                "scored_responses": 100,
                "examples": 10,
                "confidence_interval_95": [score - 0.05, score + 0.05],
                "official_reference_score": reference,
                "absolute_delta_percentage_points": (score - reference) * 100,
                "relative_score_retention": score / reference,
                "completion_cap_strata": {
                    "cap_hit": {
                        "responses": index,
                        "correct": 0,
                        "accuracy": 0.0 if index else None,
                    },
                    "not_cap_hit": {
                        "responses": 100 - index,
                        "correct": int(score * 100),
                        "accuracy": int(score * 100) / (100 - index),
                    },
                },
            },
            "performance": {
                "requests": 100,
                "successful_requests": 100,
                "failed_requests": 0,
                "truncated_requests": index,
                "finish_reason_counts": {"stop": 100 - index, "length": index},
                "length_finished_requests": index,
                "completion_cap_hit_requests": index,
                "unclosed_reasoning_requests": 0,
                "prompt_tokens": 1000,
                "completion_tokens": 4000,
                "reasoning_tokens_estimate": 3000,
                "visible_tokens_estimate": 1000,
                "completion_tokens_per_request_p50": 40,
                "completion_tokens_per_request_p95": 50,
                "completion_tokens_per_request_max": 60,
                "reasoning_tokens_per_request_p50": 30,
                "reasoning_tokens_per_request_p95": 40,
                "visible_tokens_per_request_p50": 10,
                "visible_tokens_per_request_p95": 10,
                "observed_active_run_seconds": 20.0,
                "configured_concurrency_values": [8],
                "wall_output_tokens_per_second": 200.0,
                "total_tokens_per_second": 250.0,
                "request_latency_seconds_p50": 10.0,
                "request_latency_seconds_p95": 20.0,
                "ttft_seconds_p50": 0.1,
                "ttft_seconds_p95": 0.2,
                "request_stream_decode_tokens_per_second_p50": 40.0,
                "request_stream_decode_tokens_per_second_p95": 45.0,
            },
            "protocol": {
                "configured_concurrency": 8,
                "temperature": 1.0,
                "top_p": 0.95,
                "max_completion_tokens": 28000,
            },
            "scoring_protocol": {
                "protocol": scoring_protocol,
                "sha256": scoring_protocol_hash,
                "provenance": "captured_before_scoring",
                "legacy_rows_without_fingerprint": 0,
            },
            "judge_usage": (
                {
                    "models": ["deepseek/deepseek-v4-pro"],
                    "judged_responses": 80,
                    "api_attempts": 83,
                    "failed_score_rows": 1,
                    "usage_unavailable_api_attempts": 2,
                    "prompt_tokens": 1000,
                    "completion_tokens": 500,
                    "total_tokens": 1500,
                    "reported_cost_usd": 0.125,
                    "cost_reported_responses": 80,
                    "reported_cost_is_lower_bound": True,
                }
                if name == "aime_2026"
                else None
            ),
            "artifacts": artifacts,
        }
        (report_dir / "summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )

    result = build_campaign_report(
        config, tmp_path, tmp_path / "campaign_report"
    )
    assert result["campaign_performance"]["requests"] == 200
    assert result["campaign_performance"]["completion_tokens"] == 8000
    assert result["campaign_performance"]["wall_output_tokens_per_second"] == 200
    assert result["campaign_performance"]["truncated_requests"] == 1
    assert result["campaign_performance"]["completion_cap_hit_requests"] == 1
    assert result["campaign_performance"]["truncated_rate"] == 0.005
    assert result["campaign_performance"]["completion_cap_hit_rate"] == 0.005
    assert result["campaign_performance"]["unclosed_reasoning_rate"] == 0
    assert result["suite_coverage"] == {
        "status": "complete",
        "selected_count": 2,
        "expected_count": 2,
        "selected_benchmarks": benchmark_names,
        "expected_benchmarks": benchmark_names,
        "missing_benchmarks": [],
        "optional_selected_benchmarks": [],
    }
    assert result["performance"]["gpqa_diamond"]["truncated_rate"] == 0.01
    assert result["campaign_performance"]["finish_reason_counts"] == {
        "length": 1,
        "stop": 199,
    }
    assert result["reference_aggregate"]["macro_relative_score_retention"] == pytest.approx(
        0.85
    )
    assert result["reference_aggregate"]["macro_deployment_score"] == pytest.approx(
        0.85
    )
    assert result["reference_aggregate"]["macro_official_reference_score"] == pytest.approx(
        1.0
    )
    assert result["reference_aggregate"][
        "macro_absolute_delta_percentage_points"
    ] == pytest.approx(-15.0)
    assert result["model_protocol"]["reasoning_effort"] == "high"
    assert result["protocol"]["aime_2026"]["configured_concurrency"] == 8
    assert result["publisher_reference_protocol"]["hle_default_subset"] == "text-only"
    assert result["publisher_reference_protocol"]["maximum_generation_tokens"] == 163840
    assert result["judge_usage_by_model"]["deepseek/deepseek-v4-pro"] == {
        "benchmarks": 1,
        "judged_responses": 80,
        "api_attempts": 83,
        "failed_score_rows": 1,
        "usage_unavailable_api_attempts": 2,
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "total_tokens": 1500,
        "reported_cost_usd": 0.125,
        "cost_reported_responses": 80,
        "reported_cost_is_lower_bound": True,
    }
    aime_protocol = result["reference_protocol_comparisons"]["aime_2026"]
    assert aime_protocol["temperature_match"] is True
    assert aime_protocol["top_p_match"] is True
    assert aime_protocol["completion_ceiling_match"] is False
    assert aime_protocol["scorer_comparison"] == "different"
    assert (tmp_path / "campaign_report" / "report.md").is_file()
    assert (tmp_path / "campaign_report" / "report.html").is_file()
    markdown = (tmp_path / "campaign_report" / "report.md").read_text()
    stored_summary = json.loads(
        (tmp_path / "campaign_report" / "summary.json").read_text()
    )
    assert markdown == _markdown(stored_summary)
    assert "## Protocol" in markdown
    assert "Suite coverage: **COMPLETE 2/2** required benchmarks." in markdown
    assert "### Scoring protocol seals" in markdown
    assert "## Quality and deployment-level retention" in markdown
    assert "HLE is reported separately" in markdown
    assert (
        "Unweighted macro score over the 2 matched benchmarks: deployment "
        "0.8500; publisher 1.0000; delta -15.00 pp."
        in markdown
    )
    assert "### Request-level context budgets" in markdown
    assert "must not be interpreted as isolated quantization loss" in markdown
    assert "unstarred HLE results use the text-only subset" in markdown
    assert "official GLM-5.2 release" in markdown
    assert "Generation/completion ceiling" in markdown
    assert "163840 → 28000 ≠" in markdown
    assert "Stream decode p50/p95" in markdown
    assert "TTFT p50/p95" in markdown
    assert "Usage unavailable attempts" in markdown
    assert "| deepseek/deepseek-v4-pro | 1 | 80 | 83 | 1,000 | 500 | 1 | 2 | 0.125000 |" in markdown
    assert "### Benchmark-specific quality diagnostics" in markdown
    diagnostics = markdown.split(
        "### Benchmark-specific quality diagnostics", 1
    )[1].split("## Generation performance", 1)[0]
    assert diagnostics.index("| gpqa_diamond |") < diagnostics.index(
        "- aime_2026 cap-stratified quality"
    )
    assert "### Truncation and token-shape details" in markdown
    assert "Truncated responses: 1 (0.50%)" in markdown
    assert "## Artifact provenance" in markdown
    assert "campaign assembly rehashes all six" in markdown
    assert "GLM-5.2-AWQ-INT4" in markdown
    html_report = (tmp_path / "campaign_report" / "report.html").read_text()
    assert "Quality and deployment-level retention" in html_report
    assert "isolated quantization estimate" in result[
        "reference_aggregate"
    ]["note"]

    partial_result = build_campaign_report(
        config,
        tmp_path,
        tmp_path / "partial_campaign_report",
        benchmarks=["aime_2026"],
    )
    assert partial_result["suite_coverage"] == {
        "status": "partial",
        "selected_count": 1,
        "expected_count": 2,
        "selected_benchmarks": ["aime_2026"],
        "expected_benchmarks": benchmark_names,
        "missing_benchmarks": ["gpqa_diamond"],
        "optional_selected_benchmarks": [],
    }
    partial_markdown = (
        tmp_path / "partial_campaign_report" / "report.md"
    ).read_text()
    assert "Suite coverage: **PARTIAL 1/2** required benchmarks." in partial_markdown
    assert "Missing benchmarks: gpqa_diamond." in partial_markdown
    assert "must not be presented as the final campaign report" in partial_markdown

    rejected_output = tmp_path / "rejected_partial_campaign_report"
    with pytest.raises(RuntimeError, match="selected suite is missing: gpqa_diamond"):
        build_campaign_report(
            config,
            tmp_path,
            rejected_output,
            benchmarks=["aime_2026"],
            require_complete_suite=True,
        )
    assert not rejected_output.exists()

    aime_summary_path = tmp_path / "aime_2026" / "report" / "summary.json"
    aime_summary_bytes = aime_summary_path.read_bytes()
    generation_metadata_path = (
        tmp_path / "aime_2026" / "generations.jsonl.meta.json"
    )
    generation_metadata_bytes = generation_metadata_path.read_bytes()
    generation_metadata = json.loads(generation_metadata_bytes)
    generation_metadata["complete"] = False
    generation_metadata_path.write_text(json.dumps(generation_metadata), encoding="utf-8")
    aime_summary = json.loads(aime_summary_bytes)
    aime_summary["artifacts"]["generations_metadata"]["sha256"] = sha256_file(
        generation_metadata_path
    )
    aime_summary_path.write_text(json.dumps(aime_summary), encoding="utf-8")
    with pytest.raises(RuntimeError, match="generation metadata is not complete"):
        build_campaign_report(config, tmp_path, tmp_path / "campaign_report")
    generation_metadata_path.write_bytes(generation_metadata_bytes)
    aime_summary_path.write_bytes(aime_summary_bytes)

    score_metadata_path = tmp_path / "aime_2026" / "scores.jsonl.meta.json"
    score_metadata_bytes = score_metadata_path.read_bytes()
    score_metadata = json.loads(score_metadata_bytes)
    score_metadata["generations_sha256"] = "0" * 64
    score_metadata_path.write_text(json.dumps(score_metadata), encoding="utf-8")
    aime_summary = json.loads(aime_summary_bytes)
    aime_summary["artifacts"]["scores_metadata"]["sha256"] = sha256_file(
        score_metadata_path
    )
    aime_summary_path.write_text(json.dumps(aime_summary), encoding="utf-8")
    with pytest.raises(RuntimeError, match="score metadata generations_sha256"):
        build_campaign_report(config, tmp_path, tmp_path / "campaign_report")
    score_metadata_path.write_bytes(score_metadata_bytes)
    aime_summary_path.write_bytes(aime_summary_bytes)

    gpqa_summary_path = tmp_path / "gpqa_diamond" / "report" / "summary.json"
    gpqa_summary_bytes = gpqa_summary_path.read_bytes()
    gpqa_summary = json.loads(gpqa_summary_bytes)
    gpqa_summary.pop("scoring_protocol")
    gpqa_summary_path.write_text(json.dumps(gpqa_summary), encoding="utf-8")
    with pytest.raises(RuntimeError, match="lacks scoring-protocol seal"):
        build_campaign_report(config, tmp_path, tmp_path / "campaign_report")
    gpqa_summary_path.write_bytes(gpqa_summary_bytes)

    metadata_path = tmp_path / "aime_2026" / "scores.jsonl.meta.json"
    metadata_path.write_text("tampered metadata\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="stale aime_2026 report: scores_metadata"):
        build_campaign_report(config, tmp_path, tmp_path / "campaign_report")
def test_hle_reference_protocol_comparison_records_subset_match() -> None:
    config = {
        "judges": {"reasoning": {"model": "deepseek/deepseek-v4-pro"}},
        "benchmarks": {
            "hle": {
                "scorer": "hle_judge",
                "text_only": True,
            }
        },
    }
    protocol = {
        "hle": {
            "temperature": 1.0,
            "top_p": 0.95,
            "max_completion_tokens": 28000,
        }
    }
    result = _reference_protocol_comparisons(config, protocol, ["hle"])["hle"]
    assert result["publisher_subset"] == "text-only"
    assert result["deployment_subset"] == "text-only"
    assert result["subset_match"] is True
    assert result["temperature_match"] is True
    assert result["top_p_match"] is True
    assert result["completion_ceiling_match"] is False
    assert result["publisher_scorer_or_judge"] is None
    assert result["deployment_scorer_or_judge"] == "deepseek/deepseek-v4-pro"
    assert result["scorer_comparison"] == "publisher_not_specified"


def test_campaign_report_requires_authoritative_artifact_records(tmp_path: Path) -> None:
    benchmark = "gpqa_diamond"
    report_dir = tmp_path / benchmark / "report"
    report_dir.mkdir(parents=True)
    (report_dir / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark": benchmark,
                "quality": {},
                "performance": {},
                "artifacts": {},
            }
        ),
        encoding="utf-8",
    )
    config = {
        "model": {},
        "benchmarks": {benchmark: {}},
    }
    output_dir = tmp_path / "campaign_report"

    with pytest.raises(RuntimeError, match="lacks required artifact records"):
        build_campaign_report(config, tmp_path, output_dir)

    assert not output_dir.exists()


def test_judge_preflight_validates_both_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeJudge:
        def __init__(self, config):
            self.config = config

        def complete(self, prompt):
            if self.config["model"] == "reasoning-model":
                return (
                    '{"extracted_final_answer":"4","reasoning":"match",'
                    '"correct":"yes","confidence":100,"strict":true}',
                    {"total_tokens": 10},
                    1,
                )
            return "A", {"total_tokens": 2}, 1

    monkeypatch.setattr("evaluation.glm52_eval.scoring.JudgeClient", FakeJudge)
    config = {
        "judges": {
            "reasoning": {"model": "reasoning-model", "reasoning_effort": "medium"},
            "simpleqa": {"model": "simpleqa-model"},
        }
    }
    result = preflight_judges(config, ["reasoning", "simpleqa"])
    assert result["complete"] is True
    assert result["judges"]["reasoning"]["valid"] is True
    assert result["judges"]["simpleqa"]["valid"] is True


def test_hle_judge_repairs_only_invalid_json_latex_escapes() -> None:
    parsed = _parse_hle_judge(
        r'{"extracted_final_answer":"\overline{AB}",'
        r'"reasoning":"It matches \overline{AB}.",'
        r'"correct":"yes","confidence":100,"strict":true}'
    )

    assert parsed["extracted_final_answer"] == r"\overline{AB}"
    assert parsed["reasoning"] == r"It matches \overline{AB}."
    assert parsed["correct"] == "yes"


@pytest.mark.parametrize(
    ("status", "error_type", "expected"),
    [
        (403, "access_denied", "not evidence of an empty balance"),
        (402, "reject_no_credit", "insufficient PAYG credit"),
        (404, "model_not_available", "model excluded from the key's plan"),
    ],
)
def test_judge_preflight_classifies_zenmux_status_errors(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    error_type: str,
    expected: str,
) -> None:
    class FakeStatusError(Exception):
        def __init__(self):
            super().__init__("provider request failed")
            self.status_code = status
            self.body = {
                "error": {
                    "code": str(status),
                    "type": error_type,
                    "message": "provider message",
                }
            }

    class FakeJudge:
        def __init__(self, config):
            self.config = config

        def complete(self, prompt):
            raise FakeStatusError

    monkeypatch.setattr("evaluation.glm52_eval.scoring.JudgeClient", FakeJudge)
    config = {
        "judges": {
            "reasoning": {
                "base_url_default": "https://zenmux.ai/api/v1",
                "model": "openai/gpt-5.5",
            }
        }
    }
    with pytest.raises(RuntimeError, match=expected):
        preflight_judges(config, ["reasoning"])


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "missing or invalid credentials"),
        (402, "insufficient account credits"),
        (403, "Model Terms"),
        (404, "unavailable model or provider"),
    ],
)
def test_judge_preflight_classifies_openrouter_status_errors(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    expected: str,
) -> None:
    class FakeStatusError(Exception):
        def __init__(self):
            super().__init__("provider request failed")
            self.status_code = status
            self.body = {
                "error": {
                    "code": status,
                    "message": "provider message",
                }
            }

    class FakeJudge:
        def __init__(self, config):
            self.config = config

        def complete(self, prompt):
            raise FakeStatusError

    monkeypatch.setattr("evaluation.glm52_eval.scoring.JudgeClient", FakeJudge)
    config = {
        "judges": {
            "reasoning": {
                "base_url_default": "https://openrouter.ai/api/v1",
                "model": "deepseek/deepseek-v4-pro",
            }
        }
    }
    with pytest.raises(RuntimeError, match=expected):
        preflight_judges(config, ["reasoning"])
