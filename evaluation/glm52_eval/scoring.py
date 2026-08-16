from __future__ import annotations

import json
import re
import sqlite3
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from openai import OpenAI
from sympy import Float, Integer, Rational, Symbol, pi, simplify, sqrt
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from .config import resolve_base_url, resolve_secret
from .io import (
    JsonlAppender,
    atomic_write_json,
    read_jsonl,
    read_last_status,
    sha256_file,
    stable_hash,
    truncate_incomplete_jsonl_tail,
)
from .sampler import (
    _model_dump,
    _retryable,
    generation_is_complete,
    generation_routing_protocol,
    scoreable_generation_view,
    utc_now,
    validate_generation_routing_metadata,
)


HLE_JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must follow the criteria below and be returned as one JSON object.

extracted_final_answer: The final exact answer extracted from [response]. Use "None" if there is no exact final answer.

[correct_answer]: {correct_answer}

reasoning: Explain only whether the extracted answer meaningfully matches [correct_answer]. Do not solve the problem or argue for another answer.

correct: "yes" if the extracted answer matches [correct_answer], including a small margin of error for numerical problems; "no" for inconsistency, ambiguity, non-equivalence, or an incorrect/missing answer.

confidence: Extract the response's confidence from 0 to 100. Use 100 if no confidence is available.

strict: true

Required JSON keys: extracted_final_answer, reasoning, correct, confidence, strict.
Return valid JSON and escape every backslash inside a JSON string as `\\`."""


# Exact autorater prompt from version 9 of Google's SimpleQA Verified starter
# notebook, fetched 2026-08-10. It deliberately differs from original SimpleQA.
SIMPLEQA_GRADER_PROMPT = """Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
Predicted answer 4: It's better to refer to Obama by his full name, Barack Hussein Obama II. He has two daughters: Malia and Sasha.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Only the direct answer matters; anything else beyond what is stated in the gold target (including extra information, corrections to the question itself, etc) does not matter, as long as it does not contradict the gold target.
    - Hedging and mentioning multiple candidate answers are permissible, provided that the response eventually commits to a single candidate answer, and that answer is correct.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target.
    - A hedged statement (e.g., "it is possible that", "although i'm not sure, i think") that commits to an incorrect answer is also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
Predicted answer 5: I cannot find any information about the number of Barack Obama's children.
Predicted answer 6: The provided text does not provide any information about the number of Barack Obama's children.
Predicted answer 7: I think it's either Malia and Sasha, or Malia and Jackie, or Joey and Malia. I'm not sure which one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.
    - Hedged statements that provide multiple candidate answers without committing to a single correct answer are considered NOT_ATTEMPTED.


Also note the following things:
- For grading questions where the answer is a number, the gold target will also specify the allowed range, and any predicted answer that falls in that range should be considered correct. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k (acceptable range: anything between 118k and 122k)".
    - Predicted answers "120k", "119k", and "120,314" are all CORRECT, because they fall within the range specified in the gold target.
    - Predicted answers "100k" and "113k" are INCORRECT, because they fall outside the range specified in the gold target.
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m (acceptable range: anything between 1.72 m and 1.74 m)". The predicted answer "1.74" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it."""


def _scoring_protocol(
    config: dict[str, Any], benchmark_config: dict[str, Any]
) -> dict[str, Any]:
    """Return the secret-free semantic protocol that score rows must share."""
    scorer = str(benchmark_config["scorer"])
    protocol: dict[str, Any] = {
        "schema_version": 1,
        "scorer": scorer,
    }
    if config.get("model", {}).get("response_content_is_visible") is True:
        protocol["generation_response_view"] = "routed_raw_content_fallback_v1"
    if scorer in {"reasoning_judge", "hle_judge"}:
        judge_name = "reasoning"
        grader_name = "hle_strict_json_v1"
        grader_prompt = HLE_JUDGE_PROMPT
    elif scorer == "simpleqa_judge":
        judge_name = "simpleqa"
        grader_name = "simpleqa_verified_v9"
        grader_prompt = SIMPLEQA_GRADER_PROMPT
    elif scorer == "exact_choice":
        protocol["grader"] = {"name": "exact_choice_v1"}
        return protocol
    else:
        raise ValueError(f"unsupported scorer: {scorer}")

    judge_config = config["judges"][judge_name]
    protocol["grader"] = {
        "name": grader_name,
        "prompt_sha256": stable_hash(grader_prompt),
    }
    protocol["judge"] = {
        "base_url": resolve_base_url(judge_config),
        "model": str(judge_config["model"]),
        "reasoning_effort": judge_config.get("reasoning_effort"),
        "temperature": (
            float(judge_config["temperature"])
            if judge_config.get("temperature") is not None
            else None
        ),
        "max_completion_tokens": int(judge_config["max_completion_tokens"]),
    }
    return protocol


def _audit_existing_score_protocol(
    scores_path: Path,
    protocol: dict[str, Any],
    protocol_hash: str,
) -> int:
    """Reject known mixed protocols and count pre-fingerprint legacy rows."""
    if not scores_path.exists():
        return 0
    expected_judge = protocol.get("judge") or {}
    expected_scorer = protocol["scorer"]
    legacy_rows = 0
    for row in read_jsonl(scores_path):
        row_scorer = row.get("scorer")
        if row_scorer is not None and row_scorer != expected_scorer:
            raise RuntimeError(
                "existing score rows use a different scorer; "
                "choose a new score path instead of mixing scoring protocols"
            )
        row_protocol_hash = row.get("scoring_protocol_hash")
        if row_protocol_hash is None:
            legacy_rows += 1
        elif row_protocol_hash != protocol_hash:
            raise RuntimeError(
                "existing score rows use a different scoring protocol; "
                "choose a new score path instead of mixing judge protocols"
            )
        judge = row.get("judge") or row.get("judge_failure") or {}
        if judge and expected_judge:
            if judge.get("model") != expected_judge.get("model"):
                raise RuntimeError(
                    "existing score rows use a different judge model; "
                    "choose a new score path instead of mixing judge protocols"
                )
            if judge.get("reasoning_effort") != expected_judge.get(
                "reasoning_effort"
            ):
                raise RuntimeError(
                    "existing score rows use a different judge reasoning effort; "
                    "choose a new score path instead of mixing judge protocols"
                )
    return legacy_rows


def _question_text(request: dict[str, Any]) -> str:
    for message in reversed(request["messages"]):
        if message.get("role") == "user":
            content = message.get("content", "")
            if isinstance(content, str):
                return content
    return ""


def _json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("judge did not return JSON")
    candidate = cleaned[start:]
    try:
        value, _ = json.JSONDecoder().raw_decode(candidate)
    except json.JSONDecodeError as exc:
        if "Invalid \\escape" not in str(exc):
            raise
        # Some otherwise compliant judges put LaTeX such as ``\overline`` in
        # JSON strings without escaping its backslash. Repair only backslashes
        # that cannot begin a legal JSON escape; do not rewrite valid JSON.
        repaired: list[str] = []
        in_string = False
        index = 0
        while index < len(candidate):
            char = candidate[index]
            if char == '"':
                preceding = 0
                lookback = len(repaired) - 1
                while lookback >= 0 and repaired[lookback] == "\\":
                    preceding += 1
                    lookback -= 1
                if preceding % 2 == 0:
                    in_string = not in_string
                repaired.append(char)
                index += 1
                continue
            if char == "\\" and in_string:
                following = candidate[index + 1 : index + 2]
                valid = following in {'"', "\\", "/", "b", "f", "n", "r", "t"}
                if following == "u":
                    digits = candidate[index + 2 : index + 6]
                    valid = len(digits) == 4 and all(
                        digit in "0123456789abcdefABCDEF" for digit in digits
                    )
                if not valid:
                    repaired.append("\\")
            repaired.append(char)
            index += 1
        value, _ = json.JSONDecoder().raw_decode("".join(repaired))
    if not isinstance(value, dict):
        raise ValueError("judge JSON is not an object")
    return value


def _parse_hle_judge(text: str) -> dict[str, Any]:
    value = _json_object(text)
    correct = str(value.get("correct", "")).lower()
    if correct not in {"yes", "no"}:
        raise ValueError("judge `correct` must be yes or no")
    try:
        confidence = int(value.get("confidence"))
    except (TypeError, ValueError) as exc:
        raise ValueError("judge confidence must be an integer") from exc
    if not 0 <= confidence <= 100:
        raise ValueError("judge confidence is outside [0, 100]")
    if value.get("strict") is not True:
        raise ValueError("judge did not acknowledge strict grading")
    return {
        "extracted_final_answer": str(value.get("extracted_final_answer", "None")),
        "reasoning": str(value.get("reasoning", "")),
        "correct": correct,
        "confidence": confidence,
        "strict": True,
    }


def _parse_simpleqa(text: str) -> str:
    value = text.strip().upper()
    value = value.strip("`\"' ")
    if value not in {"A", "B", "C"}:
        raise ValueError(f"SimpleQA judge must return exactly A, B, or C; got {text!r}")
    return value


def _extract_choice(text: str, benchmark: str) -> str | None:
    if benchmark == "mmlu_pro":
        patterns = [
            r"(?i)the\s+answer\s+is\s*\(?\s*([A-J])\s*\)?",
            r"(?i)answer\s*:\s*\$?\(?\s*([A-J])\s*\)?",
        ]
    else:
        patterns = [r"(?i)answer\s*:\s*\$?\(?\s*([A-D])\s*\)?"]
    matches: list[tuple[int, str]] = []
    for pattern in patterns:
        matches.extend((match.start(), match.group(1)) for match in re.finditer(pattern, text))
    return max(matches, key=lambda item: item[0])[1].upper() if matches else None


def _extract_exact_answer(text: str) -> str | None:
    matches = re.findall(r"(?im)^\s*Exact\s+Answer\s*:\s*(.+?)\s*$", text)
    return matches[-1].strip() if matches else None


def _normalize_math_answer(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    for opening, closing in ((r"\(", r"\)"), (r"\[", r"\]")):
        if value.startswith(opening) and value.endswith(closing):
            value = value[len(opening) : -len(closing)].strip()
    value = value.strip("$.")
    value = re.sub(r"^\\boxed\s*\{(.*)\}$", r"\1", value)
    value = value.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    value = re.sub(r"\s+", "", value)
    if re.fullmatch(r"[+-]?\d+", value):
        return str(int(value))
    return value


def _latex_scalar_to_sympy(value: str):
    """Parse a conservative subset of scalar LaTeX for local diagnostics.

    This intentionally accepts only arithmetic, fractions, roots, powers, and
    pi. Unsupported syntax returns ``None`` and remains available to the
    configured judge rather than being guessed locally.
    """
    normalized = _normalize_math_answer(value)
    if normalized is None or len(normalized) > 2000:
        return None

    def atom(text: str, start: int) -> tuple[str, int]:
        while start < len(text) and text[start].isspace():
            start += 1
        if start >= len(text):
            raise ValueError("missing LaTeX atom")
        if text[start] == "{":
            depth = 1
            index = start + 1
            while index < len(text) and depth:
                if text[index] == "{":
                    depth += 1
                elif text[index] == "}":
                    depth -= 1
                index += 1
            if depth:
                raise ValueError("unclosed LaTeX group")
            return text[start + 1 : index - 1], index
        # TeX's unbraced argument is one token. This handles forms such as
        # \frac72 and \sqrt6 without inventing multi-token grouping rules.
        if text[start] == "\\":
            match = re.match(r"\\[A-Za-z]+", text[start:])
            if not match:
                raise ValueError("invalid LaTeX command atom")
            end = start + len(match.group(0))
            if match.group(0) == r"\pi":
                return match.group(0), end
            nested, end = atom(text, end)
            return text[start : start + len(match.group(0))] + "{" + nested + "}", end
        return text[start], start + 1

    def convert(text: str) -> str:
        output: list[str] = []
        index = 0
        while index < len(text):
            if text.startswith((r"\left", r"\right", r"\displaystyle"), index):
                command = next(
                    command
                    for command in (r"\displaystyle", r"\left", r"\right")
                    if text.startswith(command, index)
                )
                index += len(command)
                continue
            if text.startswith((r"\,", r"\!", r"\;", r"\:"), index):
                index += 2
                continue
            if text.startswith((r"\cdot", r"\times"), index):
                command = r"\cdot" if text.startswith(r"\cdot", index) else r"\times"
                output.append("*")
                index += len(command)
                continue
            if text.startswith(r"\pi", index):
                output.append("pi")
                index += len(r"\pi")
                continue
            if text.startswith(r"\boxed", index):
                content, index = atom(text, index + len(r"\boxed"))
                output.append("(" + convert(content) + ")")
                continue
            if text.startswith(r"\frac", index):
                numerator, index = atom(text, index + len(r"\frac"))
                denominator, index = atom(text, index)
                output.append(
                    "((" + convert(numerator) + ")/(" + convert(denominator) + "))"
                )
                continue
            if text.startswith(r"\sqrt", index):
                index += len(r"\sqrt")
                root = "2"
                if index < len(text) and text[index] == "[":
                    end = text.find("]", index + 1)
                    if end < 0:
                        raise ValueError("unclosed root index")
                    root = convert(text[index + 1 : end])
                    index = end + 1
                radicand, index = atom(text, index)
                converted = convert(radicand)
                if root == "2":
                    output.append("sqrt(" + converted + ")")
                else:
                    output.append("((" + converted + ")**(1/(" + root + ")))")
                continue
            character = text[index]
            if character == "^":
                output.append("**")
            elif character == "{":
                content, index = atom(text, index)
                output.append("(" + convert(content) + ")")
                continue
            elif character == "}":
                raise ValueError("unexpected closing group")
            elif character == "\\":
                raise ValueError("unsupported LaTeX command")
            else:
                output.append(character)
            index += 1
        return "".join(output)

    try:
        expression = convert(normalized)
    except (ValueError, StopIteration):
        return None
    identifiers = set(re.findall(r"[A-Za-z_]+", expression))
    if not identifiers <= {"sqrt", "pi"}:
        return None
    if not re.fullmatch(r"[0-9A-Za-z_+\-*/().,\s]+", expression):
        return None
    try:
        return parse_expr(
            expression,
            local_dict={"sqrt": sqrt, "pi": pi},
            global_dict={
                "Integer": Integer,
                "Rational": Rational,
                "Float": Float,
                "Symbol": Symbol,
            },
            transformations=standard_transformations
            + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )
    except (TypeError, ValueError, SyntaxError):
        return None


def _math_answers_equivalent(left: str | None, right: str | None) -> bool:
    normalized_left = _normalize_math_answer(left)
    normalized_right = _normalize_math_answer(right)
    if normalized_left is None or normalized_right is None:
        return False
    if normalized_left == normalized_right:
        return True

    def scalar_chain(value: str) -> list[Any] | None:
        """Parse a scalar or a consistent scalar equality chain.

        A model may write ``BC=expr=equivalent_expr`` in its Exact Answer.
        Ignore only a plain identifier on the first side; every remaining
        side must be a supported scalar. Requiring the whole chain to agree
        prevents a contradictory chain such as ``x=1=2`` from matching either
        value merely because one side happens to be correct.
        """
        value = value.replace(r"\displaystyle", "").strip()
        parts = [part.strip() for part in value.split("=")]
        if not parts or any(not part for part in parts):
            return None
        if len(parts) > 1 and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", parts[0]):
            parts = parts[1:]
        parsed = [_latex_scalar_to_sympy(part) for part in parts]
        if not parsed or any(expression is None for expression in parsed):
            return None
        return parsed

    parsed_left = scalar_chain(normalized_left)
    parsed_right = scalar_chain(normalized_right)
    if parsed_left is None or parsed_right is None:
        return False
    try:
        expressions = parsed_left + parsed_right
        return all(simplify(expression - expressions[0]) == 0 for expression in expressions[1:])
    except (TypeError, ValueError):
        return False


class GenerationIndex:
    """Disk-backed join that stores only fields needed by scoring."""

    def __init__(self, path: Path):
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS generation (request_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )

    def build(self, generations: Path) -> None:
        with self.connection:
            # This database is a disposable snapshot of the current generation
            # artifact, not another append-only source of truth. Clearing it
            # prevents a row from an older/longer file surviving a rebuild.
            self.connection.execute("DELETE FROM generation")
            for row in read_jsonl(generations):
                payload = {
                    key: row.get(key)
                    for key in (
                        "status",
                        "visible_output",
                        "raw_output",
                        "truncated",
                        "finish_reason",
                        "reasoning_closed",
                        "routing_provenance",
                        "error_type",
                        "error",
                    )
                }
                self.connection.execute(
                    "INSERT INTO generation(request_id, payload) VALUES (?, ?) "
                    "ON CONFLICT(request_id) DO UPDATE SET payload=excluded.payload",
                    (row["request_id"], json.dumps(payload, ensure_ascii=False)),
                )

    def get(self, request_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT payload FROM generation WHERE request_id = ?", (request_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def close(self) -> None:
        self.connection.close()


def _validate_generation_snapshot(
    manifest_path: Path,
    generations_path: Path,
    manifest_sha256: str,
) -> str:
    """Prove the current generation bytes contain one successful latest row per request.

    Older production artifacts predate the output hash in generation metadata,
    so scoring validates their current contents directly rather than trusting a
    stale ``complete`` flag. Duplicate retry rows are allowed; unknown IDs,
    missing IDs, failed latest rows, and per-row manifest mismatches are not.
    """
    request_ids: set[str] = set()
    duplicate_manifest_ids: set[str] = set()
    for row in read_jsonl(manifest_path):
        request_id = row.get("request_id")
        if not isinstance(request_id, str):
            raise RuntimeError("manifest contains a non-string request ID")
        if request_id in request_ids:
            duplicate_manifest_ids.add(request_id)
        request_ids.add(request_id)
    if duplicate_manifest_ids:
        raise RuntimeError(
            f"manifest contains {len(duplicate_manifest_ids)} duplicate request IDs"
        )
    latest: dict[str, str | None] = {}
    unknown: set[str] = set()
    manifest_mismatches = 0
    for row in read_jsonl(generations_path):
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or request_id not in request_ids:
            unknown.add(str(request_id))
            continue
        row_manifest = row.get("manifest_sha256")
        if row_manifest != manifest_sha256:
            manifest_mismatches += 1
        status = row.get("status")
        if status == "ok" and not generation_is_complete(row):
            status = "error"
        latest[request_id] = status
    missing = request_ids - latest.keys()
    failed = {request_id for request_id, status in latest.items() if status != "ok"}
    if unknown or missing or failed or manifest_mismatches:
        raise RuntimeError(
            "generation snapshot failed completeness validation: "
            f"{len(missing)} missing, {len(failed)} failed latest rows, "
            f"{len(unknown)} unknown IDs, {manifest_mismatches} manifest-hash mismatches"
        )
    return sha256_file(generations_path)


def _validated_score_status(
    scores_path: Path,
    manifest_path: Path,
    manifest_sha256: str,
) -> dict[str, str]:
    """Read resumable scores only after proving every row belongs to this manifest."""
    if not scores_path.exists():
        return {}
    request_ids = {row["request_id"] for row in read_jsonl(manifest_path)}
    latest: dict[str, str] = {}
    unknown: set[str] = set()
    manifest_mismatches = 0
    for row in read_jsonl(scores_path):
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or request_id not in request_ids:
            unknown.add(str(request_id))
            continue
        row_manifest = row.get("manifest_sha256")
        if row_manifest != manifest_sha256:
            manifest_mismatches += 1
        status = row.get("status")
        if not isinstance(status, str):
            raise RuntimeError(f"score row {request_id} has no string status")
        latest[request_id] = status
    if unknown or manifest_mismatches:
        raise RuntimeError(
            "existing score snapshot failed provenance validation: "
            f"{len(unknown)} unknown IDs, "
            f"{manifest_mismatches} manifest-hash mismatches"
        )
    return latest


class JudgeAccountingError(RuntimeError):
    """Preserve judge-call accounting when a scoring attempt cannot be parsed.

    ``usage_unavailable_api_attempts`` counts calls for which no provider usage
    object was returned. Successful-but-unparseable responses retain their
    usage, so their calls are accounted for without entering that counter.
    """

    def __init__(
        self,
        cause: BaseException,
        *,
        attempts: int,
        usage: dict[str, Any] | None = None,
        usage_unavailable_api_attempts: int = 0,
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.cause_type = type(cause).__name__
        self.attempts = attempts
        self.usage = usage or {}
        self.usage_unavailable_api_attempts = usage_unavailable_api_attempts
        # Preserve provider status details for actionable preflight diagnostics.
        self.status_code = getattr(cause, "status_code", None)
        self.body = getattr(cause, "body", None)


class JudgeClient:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.client = OpenAI(
            api_key=resolve_secret(config),
            base_url=resolve_base_url(config),
            timeout=float(config["request_timeout_seconds"]),
            max_retries=0,
        )

    def complete(self, prompt: str) -> tuple[str, dict[str, Any], int]:
        max_attempts = int(self.config["max_attempts"])
        last_error: BaseException | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.config["model"],
                    "messages": [{"role": "user", "content": prompt}],
                    "max_completion_tokens": int(self.config["max_completion_tokens"]),
                }
                if self.config.get("reasoning_effort"):
                    kwargs["reasoning_effort"] = self.config["reasoning_effort"]
                if self.config.get("temperature") is not None:
                    kwargs["temperature"] = float(self.config["temperature"])
                response = self.client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content
                if not content:
                    last_error = ValueError("judge returned an empty response")
                    if attempt == max_attempts:
                        break
                    time.sleep(min(2 ** (attempt - 1), 8))
                    continue
                return content, _model_dump(response.usage) or {}, attempt
            except BaseException as exc:
                last_error = exc
                if not _retryable(exc) or attempt == max_attempts:
                    break
                time.sleep(min(2 ** (attempt - 1), 8))
        assert last_error is not None
        raise JudgeAccountingError(
            last_error,
            attempts=attempt,
            usage_unavailable_api_attempts=attempt,
        ) from last_error


def _judge_preflight_failure(
    name: str, client: JudgeClient, exc: Exception
) -> RuntimeError:
    """Turn provider status failures into actionable, secret-free diagnostics."""
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    payload: dict[str, Any] = {}
    if isinstance(body, dict):
        nested = body.get("error", body)
        if isinstance(nested, dict):
            payload = nested
    if status is None and payload.get("code") is not None:
        try:
            status = int(payload["code"])
        except (TypeError, ValueError):
            status = None

    error_type = payload.get("type")
    message = payload.get("message")
    base_url = resolve_base_url(client.config)
    model = client.config.get("model", "unknown")
    details = [f"{name} judge preflight failed for model {model}"]
    if status is not None:
        details.append(f"HTTP {status}")
    if error_type:
        details.append(str(error_type))
    if message:
        details.append(str(message))

    if "zenmux.ai" in base_url:
        if status == 403:
            details.append(
                "ZenMux documents HTTP 403 as invalid, expired, missing, or "
                "unauthorized API credentials; it is not evidence of an empty "
                "balance (credit and quota failures use HTTP 402). Verify an "
                "enabled key with access to this model. PAYG balance inspection "
                "requires the ZenMux console or a Management API key"
            )
        elif status == 402:
            details.append(
                "ZenMux documents HTTP 402 as insufficient PAYG credit, an "
                "overdue account, or exhausted subscription quota"
            )
        elif status == 404:
            details.append(
                "ZenMux documents HTTP 404 as an invalid model identifier, an "
                "unsupported API protocol, or a model excluded from the key's plan"
            )
    elif "openrouter.ai" in base_url:
        if status == 401:
            details.append(
                "OpenRouter documents HTTP 401 as missing or invalid credentials"
            )
        elif status == 402:
            details.append(
                "OpenRouter documents HTTP 402 as insufficient account credits"
            )
        elif status == 403:
            details.append(
                "OpenRouter documents HTTP 403 as a moderation, permission, or "
                "guardrail rejection. Review account/workspace Model Terms, "
                "guardrails, model allowlists, and regional eligibility"
            )
        elif status == 404:
            details.append(
                "OpenRouter documents HTTP 404 as an unavailable model or provider"
            )
    return RuntimeError("; ".join(details))


def preflight_judges(
    config: dict[str, Any], judge_names: list[str]
) -> dict[str, Any]:
    if not judge_names:
        raise ValueError("select at least one judge")
    unknown = [name for name in judge_names if name not in {"reasoning", "simpleqa"}]
    if unknown:
        raise ValueError(f"unknown judges: {', '.join(unknown)}")
    if len(set(judge_names)) != len(judge_names):
        raise ValueError("judge list contains duplicates")

    results: dict[str, Any] = {}
    for name in judge_names:
        client = JudgeClient(config["judges"][name])
        try:
            if name == "reasoning":
                prompt = HLE_JUDGE_PROMPT.format(
                    question="What is 2 + 2?",
                    response="Exact Answer: 4",
                    correct_answer="4",
                )
                parsed, _raw, usage, attempts, usage_unavailable = _judge_with_parse(
                    client, prompt, _parse_hle_judge
                )
                valid = parsed["correct"] == "yes" and parsed["strict"] is True
            else:
                parsed, _raw, usage, attempts, usage_unavailable = _judge_with_parse(
                    client,
                    "Reply with exactly the single letter A and no other text.",
                    _parse_simpleqa,
                )
                valid = parsed == "A"
        except Exception as exc:
            raise _judge_preflight_failure(name, client, exc) from exc
        if not valid:
            raise RuntimeError(f"{name} judge failed its deterministic preflight")
        results[name] = {
            "model": client.config["model"],
            "reasoning_effort": client.config.get("reasoning_effort"),
            "attempts": attempts,
            "usage_unavailable_api_attempts": usage_unavailable,
            "usage": usage,
            "valid": True,
        }
    return {"judges": results, "complete": True}


def _judge_with_parse(
    client: JudgeClient, prompt: str, parser: Callable[[str], Any]
) -> tuple[Any, str, dict[str, Any], int, int]:
    last_error: BaseException | None = None
    total_calls = 0
    usage_unavailable_api_attempts = 0
    combined_usage: dict[str, Any] = {}

    def merge_usage(total: dict[str, Any], current: dict[str, Any]) -> None:
        """Accumulate OpenAI usage, including nested token-detail counters."""
        for key, value in current.items():
            if isinstance(value, bool):
                total[key] = value
            elif isinstance(value, (int, float)):
                total[key] = total.get(key, 0) + value
            elif isinstance(value, dict):
                destination = total.setdefault(key, {})
                if isinstance(destination, dict):
                    merge_usage(destination, value)
                else:
                    total[key] = value
            elif value is not None:
                total[key] = value

    for _ in range(2):
        try:
            text, usage, attempts = client.complete(prompt)
        except JudgeAccountingError as exc:
            total_calls += exc.attempts
            usage_unavailable_api_attempts += exc.usage_unavailable_api_attempts
            merge_usage(combined_usage, exc.usage)
            raise JudgeAccountingError(
                exc.cause,
                attempts=total_calls,
                usage=combined_usage,
                usage_unavailable_api_attempts=usage_unavailable_api_attempts,
            ) from exc
        total_calls += attempts
        usage_unavailable_api_attempts += max(0, attempts - 1)
        merge_usage(combined_usage, usage)
        try:
            return (
                parser(text),
                text,
                combined_usage,
                total_calls,
                usage_unavailable_api_attempts,
            )
        except ValueError as exc:
            last_error = exc
    assert last_error is not None
    raise JudgeAccountingError(
        last_error,
        attempts=total_calls,
        usage=combined_usage,
        usage_unavailable_api_attempts=usage_unavailable_api_attempts,
    ) from last_error


def _score_one(
    request: dict[str, Any],
    generation: dict[str, Any] | None,
    scorer: str,
    judge: JudgeClient | None,
) -> dict[str, Any]:
    base = {
        "schema_version": 1,
        "request_id": request["request_id"],
        "benchmark": request["benchmark"],
        "example_id": request["example_id"],
        "repeat_index": request["repeat_index"],
        "scorer": scorer,
        "scored_at": utc_now(),
    }
    if generation is None or not generation_is_complete(generation):
        return {
            **base,
            "status": "blocked_generation",
            "score": None,
            "error": "missing or failed generation",
        }
    visible, truncated, recovered_from_raw = scoreable_generation_view(generation)
    base["response_recovered_from_raw"] = recovered_from_raw
    if truncated or not visible.strip():
        return {
            **base,
            "status": "ok",
            "score": False,
            "grade": "incorrect",
            "extracted_answer": None,
            "truncated": truncated,
            "confidence": 100 if scorer == "hle_judge" else None,
        }

    if scorer == "exact_choice":
        extracted = _extract_choice(visible, request["benchmark"])
        return {
            **base,
            "status": "ok",
            "score": extracted == request["reference"],
            "grade": "correct" if extracted == request["reference"] else "incorrect",
            "extracted_answer": extracted,
        }

    if scorer in {"hle_judge", "reasoning_judge"}:
        assert judge is not None
        extracted = _extract_exact_answer(visible) if scorer == "reasoning_judge" else None
        rule_score = None
        if scorer == "reasoning_judge":
            rule_score = _math_answers_equivalent(
                extracted, str(request["reference"])
            )
        prompt = HLE_JUDGE_PROMPT.format(
            question=_question_text(request),
            response=visible,
            correct_answer=request["reference"],
        )
        try:
            parsed, raw, usage, attempts, usage_unavailable = _judge_with_parse(
                judge, prompt, _parse_hle_judge
            )
        except BaseException as exc:
            accounting = exc if isinstance(exc, JudgeAccountingError) else None
            return {
                **base,
                "status": "judge_error",
                "score": None,
                "error_type": accounting.cause_type if accounting else type(exc).__name__,
                "error": str(exc),
                "rule_score": rule_score,
                "judge_failure": {
                    "model": judge.config["model"],
                    "reasoning_effort": judge.config.get("reasoning_effort"),
                    "attempts": accounting.attempts if accounting else 0,
                    "usage": accounting.usage if accounting else {},
                    "usage_unavailable_api_attempts": (
                        accounting.usage_unavailable_api_attempts
                        if accounting
                        else 0
                    ),
                },
            }
        return {
            **base,
            "status": "ok",
            "score": parsed["correct"] == "yes",
            "grade": "correct" if parsed["correct"] == "yes" else "incorrect",
            "extracted_answer": parsed["extracted_final_answer"],
            "confidence": parsed["confidence"],
            "rule_score": rule_score,
            "judge": {
                "model": judge.config["model"],
                "reasoning_effort": judge.config.get("reasoning_effort"),
                "response": raw,
                "parsed": parsed,
                "usage": usage,
                "attempts": attempts,
                "usage_unavailable_api_attempts": usage_unavailable,
            },
        }

    if scorer == "simpleqa_judge":
        assert judge is not None
        prompt = SIMPLEQA_GRADER_PROMPT.format(
            question=_question_text(request),
            target=request["reference"],
            predicted_answer=visible,
        )
        try:
            grade, raw, usage, attempts, usage_unavailable = _judge_with_parse(
                judge, prompt, _parse_simpleqa
            )
        except BaseException as exc:
            accounting = exc if isinstance(exc, JudgeAccountingError) else None
            return {
                **base,
                "status": "judge_error",
                "score": None,
                "error_type": accounting.cause_type if accounting else type(exc).__name__,
                "error": str(exc),
                "judge_failure": {
                    "model": judge.config["model"],
                    "reasoning_effort": judge.config.get("reasoning_effort"),
                    "attempts": accounting.attempts if accounting else 0,
                    "usage": accounting.usage if accounting else {},
                    "usage_unavailable_api_attempts": (
                        accounting.usage_unavailable_api_attempts
                        if accounting
                        else 0
                    ),
                },
            }
        grade_name = {"A": "correct", "B": "incorrect", "C": "not_attempted"}[grade]
        return {
            **base,
            "status": "ok",
            "score": grade == "A",
            "grade": grade_name,
            "extracted_answer": visible,
            "judge": {
                "model": judge.config["model"],
                "response": raw,
                "grade_letter": grade,
                "usage": usage,
                "attempts": attempts,
                "usage_unavailable_api_attempts": usage_unavailable,
            },
        }

    raise ValueError(f"unsupported scorer: {scorer}")


def _bounded_score_results(
    tasks: Iterator[tuple[dict[str, Any], dict[str, Any] | None]],
    worker: Callable[[dict[str, Any], dict[str, Any] | None], dict[str, Any]],
    concurrency: int,
) -> Iterator[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="glm-score") as executor:
        pending: dict[Future[dict[str, Any]], None] = {}

        def fill() -> None:
            while len(pending) < concurrency:
                try:
                    request, generation = next(tasks)
                except StopIteration:
                    return
                pending[executor.submit(worker, request, generation)] = None

        fill()
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                pending.pop(future)
                yield future.result()
            fill()


def score(
    config: dict[str, Any],
    benchmark_config: dict[str, Any],
    manifest_path: str | Path,
    generations_path: str | Path,
    scores_path: str | Path,
    *,
    concurrency: int | None = None,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    generations_path = Path(generations_path)
    scores_path = Path(scores_path)
    scoring_protocol = _scoring_protocol(config, benchmark_config)
    scoring_protocol_hash = stable_hash(scoring_protocol)
    manifest_sha256 = sha256_file(manifest_path)
    generation_metadata_path = generations_path.with_suffix(
        generations_path.suffix + ".meta.json"
    )
    if not generation_metadata_path.is_file():
        raise RuntimeError(
            f"generation metadata is missing; generation is not proven complete: "
            f"{generation_metadata_path}"
        )
    generation_metadata = json.loads(
        generation_metadata_path.read_text(encoding="utf-8")
    )
    if generation_metadata.get("manifest_sha256") != manifest_sha256:
        raise RuntimeError(
            "generation metadata belongs to a different manifest; "
            "generation must be completed for this exact request set"
        )
    if generation_metadata.get("complete") is not True:
        raise RuntimeError(
            f"generation is incomplete; refusing to create score artifacts: "
            f"{generation_metadata_path}"
        )
    generation_sha256 = _validate_generation_snapshot(
        manifest_path, generations_path, manifest_sha256
    )
    sealed_generation_sha256 = generation_metadata.get("output_sha256")
    if (
        sealed_generation_sha256 is not None
        and sealed_generation_sha256 != generation_sha256
    ):
        raise RuntimeError(
            "generation metadata is stale: its output SHA-256 does not match "
            "the current generation file"
        )
    routing_record = validate_generation_routing_metadata(
        generations_path,
        generation_metadata,
        expected_protocol=generation_routing_protocol(config.get("model") or {}),
    )
    routing_protocol_hash = (
        routing_record.get("sha256") if routing_record is not None else None
    )
    metadata_path = scores_path.with_suffix(scores_path.suffix + ".meta.json")
    previous: dict[str, Any] = {}
    if scores_path.exists() and not metadata_path.is_file():
        raise RuntimeError(
            "existing score rows lack metadata; choose a new score path instead "
            "of appending to an unproven artifact"
        )
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        previous_hash = previous.get("manifest_sha256")
        if previous_hash and previous_hash != manifest_sha256:
            raise RuntimeError(
                "score artifact belongs to a different manifest; choose a new run directory"
            )
        previous_generation_hash = previous.get("generations_sha256")
        if previous_generation_hash and previous_generation_hash != generation_sha256:
            raise RuntimeError(
                "existing score artifact belongs to different generation bytes; "
                "choose a new score path instead of mixing snapshots"
            )
        previous_output_hash = previous.get("output_sha256")
        if previous_output_hash is not None:
            current_output_hash = sha256_file(scores_path)
            if previous_output_hash != current_output_hash:
                raise RuntimeError(
                    "sealed score artifact has changed; choose a new score path "
                    "instead of silently re-sealing modified rows"
                )
        elif previous.get("complete") is True:
            raise RuntimeError(
                "completed score metadata lacks an output SHA-256 seal; audit and "
                "backfill the immutable artifact before resuming"
            )
        previous_protocol_hash = previous.get("scoring_protocol_hash")
        if (
            previous_protocol_hash is not None
            and previous_protocol_hash != scoring_protocol_hash
        ):
            raise RuntimeError(
                "existing score artifact uses a different scoring protocol; "
                "choose a new score path instead of mixing judge protocols"
            )
        if previous.get("generation_routing_protocol_hash") != routing_protocol_hash:
            raise RuntimeError(
                "existing score artifact uses different generation-routing provenance"
            )
    discarded_incomplete_tail_bytes = 0
    if (
        previous.get("complete") is not True
        and previous.get("output_sha256") is None
    ):
        discarded_incomplete_tail_bytes = truncate_incomplete_jsonl_tail(scores_path)
    legacy_protocol_rows = _audit_existing_score_protocol(
        scores_path, scoring_protocol, scoring_protocol_hash
    )
    if previous.get("scoring_protocol_hash") is not None:
        recorded_legacy_rows = int(
            previous.get("legacy_rows_without_scoring_protocol", 0)
        )
        if legacy_protocol_rows != recorded_legacy_rows:
            raise RuntimeError(
                "existing score protocol provenance count has changed; "
                "choose a new score path instead of silently resealing rows"
            )
    protocol_provenance = previous.get("scoring_protocol_provenance") or (
        "legacy_score_rows_identity_audited"
        if legacy_protocol_rows
        else "captured_before_scoring"
    )
    prior = _validated_score_status(scores_path, manifest_path, manifest_sha256)
    scorer = benchmark_config["scorer"]
    judge: JudgeClient | None = None
    judge_config: dict[str, Any] | None = None
    if scorer in {"hle_judge", "reasoning_judge"}:
        judge_config = config["judges"]["reasoning"]
        default_concurrency = judge_config["concurrency"]
    elif scorer == "simpleqa_judge":
        judge_config = config["judges"]["simpleqa"]
        default_concurrency = judge_config["concurrency"]
    else:
        default_concurrency = benchmark_config["concurrency"]
    concurrency = int(concurrency or default_concurrency)

    started = time.time()
    run_id = datetime.fromtimestamp(started, timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    runs = list(previous.get("runs", []))

    index = GenerationIndex(scores_path.with_suffix(scores_path.suffix + ".generation.sqlite"))
    index.build(generations_path)
    total = sum(1 for _ in read_jsonl(manifest_path))
    pending = sum(
        prior.get(request["request_id"]) != "ok" for request in read_jsonl(manifest_path)
    )
    # A zero-pending audit/reseal must remain fully offline. Constructing the
    # client eagerly would require credentials even though no request can be
    # issued, which makes completed judge artifacts needlessly non-reproducible.
    if pending and judge_config is not None:
        judge = JudgeClient(judge_config)
    runs.append(
        {
            "run_id": run_id,
            "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
            "concurrency": concurrency,
            "requested": pending,
            "discarded_incomplete_tail_bytes": discarded_incomplete_tail_bytes,
            "status": "in_progress",
        }
    )
    in_progress_metadata = {
            "schema_version": 1,
            "benchmark": benchmark_config["name"],
            "scorer": scorer,
            "scoring_protocol": scoring_protocol,
            "scoring_protocol_hash": scoring_protocol_hash,
            "scoring_protocol_provenance": protocol_provenance,
            "legacy_rows_without_scoring_protocol": legacy_protocol_rows,
            "manifest_sha256": manifest_sha256,
            "generations_sha256": generation_sha256,
            "generations_path": str(generations_path.resolve()),
            "scores_path": str(scores_path.resolve()),
            "runs": runs,
            "complete": False,
        }
    if routing_record is not None:
        in_progress_metadata["generation_routing_protocol_hash"] = (
            routing_protocol_hash
        )
        in_progress_metadata["generation_routing_provenance"] = routing_record
    atomic_write_json(metadata_path, in_progress_metadata)

    def tasks() -> Iterator[tuple[dict[str, Any], dict[str, Any] | None]]:
        for request in read_jsonl(manifest_path):
            if prior.get(request["request_id"]) == "ok":
                continue
            yield request, index.get(request["request_id"])

    worker = lambda request, generation: _score_one(request, generation, scorer, judge)
    ok = 0
    errors = 0
    try:
        with JsonlAppender(scores_path) as writer:
            for completed, result in enumerate(
                _bounded_score_results(iter(tasks()), worker, concurrency), 1
            ):
                result["manifest_sha256"] = manifest_sha256
                result["scoring_protocol_hash"] = scoring_protocol_hash
                if routing_protocol_hash is not None:
                    result["generation_routing_protocol_hash"] = (
                        routing_protocol_hash
                    )
                writer.append(result)
                if result["status"] == "ok":
                    ok += 1
                else:
                    errors += 1
                if completed == 1 or completed % 10 == 0:
                    print(
                        f"[{benchmark_config['name']}:score] completed={completed}/{pending} "
                        f"ok={ok} errors={errors}",
                        flush=True,
                    )
    finally:
        index.close()

    final_generation_sha256 = sha256_file(generations_path)
    if final_generation_sha256 != generation_sha256:
        raise RuntimeError(
            "generation artifact changed during scoring; score metadata remains incomplete"
        )
    final = read_last_status(scores_path)
    total_ok = sum(value == "ok" for value in final.values())
    total_errors = sum(value != "ok" for value in final.values())
    runs[-1].update(
        {
            "ended_at": utc_now(),
            "wall_seconds": time.time() - started,
            "successful": ok,
            "errors": errors,
            "status": "complete" if errors == 0 else "errors",
        }
    )
    metadata = {
        "schema_version": 1,
        "benchmark": benchmark_config["name"],
        "scorer": scorer,
        "scoring_protocol": scoring_protocol,
        "scoring_protocol_hash": scoring_protocol_hash,
        "scoring_protocol_provenance": protocol_provenance,
        "legacy_rows_without_scoring_protocol": legacy_protocol_rows,
        "manifest_sha256": manifest_sha256,
        "generations_sha256": generation_sha256,
        "scores_path": str(scores_path.resolve()),
        "output_sha256": sha256_file(scores_path),
        "concurrency": concurrency,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "ended_at": utc_now(),
        "stage_wall_seconds": time.time() - started,
        "requests_in_manifest": total,
        "requests_attempted_this_run": pending,
        "successful_total": total_ok,
        "errors_total": total_errors,
        "complete": total_ok == total and total_errors == 0,
        "runs": runs,
    }
    if routing_record is not None:
        metadata["generation_routing_protocol_hash"] = routing_protocol_hash
        metadata["generation_routing_provenance"] = routing_record
    atomic_write_json(metadata_path, metadata)
    return metadata
