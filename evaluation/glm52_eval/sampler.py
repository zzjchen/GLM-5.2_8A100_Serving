from __future__ import annotations

import copy
import json
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import openai
from openai import OpenAI

from .config import resolve_base_url, resolve_secret
from .io import (
    JsonlAppender,
    atomic_write_json,
    read_jsonl,
    sha256_file,
    stable_hash,
    truncate_incomplete_jsonl_tail,
)


class IncompleteStreamError(RuntimeError):
    """The server ended a streamed request without a scoreable final reason."""


class RoutingProvenanceError(RuntimeError):
    """A routed response did not prove the configured model/provider route."""


def _normalized_route_name(value: Any) -> str:
    return "".join(character for character in str(value).lower() if character.isalnum())


def generation_routing_protocol(model_config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the validated, secret-free routing contract for control generation."""
    provenance = model_config.get("routing_provenance")
    if provenance is None:
        return None
    if not isinstance(provenance, dict):
        raise RoutingProvenanceError("model.routing_provenance must be a mapping")
    extra_body = model_config.get("request_extra_body") or {}
    provider = extra_body.get("provider") if isinstance(extra_body, dict) else None
    if not isinstance(provider, dict):
        raise RoutingProvenanceError(
            "routed generation requires request_extra_body.provider"
        )
    expected_model = str(provenance.get("expected_model") or model_config["served_model"])
    model_aliases = provenance.get("model_aliases") or []
    if not isinstance(model_aliases, list) or any(
        not isinstance(value, str) for value in model_aliases
    ):
        raise RoutingProvenanceError("routing model_aliases must be a list of strings")
    expected_provider = provenance.get("expected_provider")
    expected_quantization = provenance.get("expected_quantization")
    if not isinstance(expected_provider, str) or not expected_provider:
        raise RoutingProvenanceError("routing provenance requires expected_provider")
    only = provider.get("only")
    if (
        not isinstance(only, list)
        or len(only) != 1
        or _normalized_route_name(only[0])
        != _normalized_route_name(expected_provider)
    ):
        raise RoutingProvenanceError(
            "provider.only must contain exactly the expected control provider"
        )
    if provider.get("allow_fallbacks") is not False:
        raise RoutingProvenanceError("control provider fallbacks must be disabled")
    quantizations = provider.get("quantizations")
    if (
        not isinstance(expected_quantization, str)
        or not isinstance(quantizations, list)
        or [str(value).lower() for value in quantizations]
        != [expected_quantization.lower()]
    ):
        raise RoutingProvenanceError(
            "provider.quantizations must contain exactly the expected quantization"
        )
    aliases = provenance.get("provider_aliases") or []
    if not isinstance(aliases, list) or any(not isinstance(value, str) for value in aliases):
        raise RoutingProvenanceError("routing provider_aliases must be a list of strings")
    return {
        "schema_version": 1,
        "requested_model": str(model_config["served_model"]),
        "expected_model": expected_model,
        "model_aliases": [expected_model, *model_aliases],
        "expected_provider": expected_provider,
        "provider_aliases": [expected_provider, *aliases],
        "expected_quantization": expected_quantization.lower(),
        "provider_preferences": copy.deepcopy(provider),
    }


def _validate_routing_record(
    record: Any, protocol: dict[str, Any], protocol_hash: str
) -> None:
    if not isinstance(record, dict) or record.get("validated") is not True:
        raise RoutingProvenanceError("generation row lacks validated routing provenance")
    if record.get("protocol_sha256") != protocol_hash:
        raise RoutingProvenanceError("generation row routing-protocol hash mismatch")
    if record.get("requested_model") != protocol["requested_model"]:
        raise RoutingProvenanceError("generation row requested-model provenance mismatch")
    if record.get("provider_preferences") != protocol["provider_preferences"]:
        raise RoutingProvenanceError("generation row provider preferences mismatch")
    if str(record.get("response_model")) not in set(protocol["model_aliases"]):
        raise RoutingProvenanceError("control response used an unexpected model")
    allowed_providers = {
        _normalized_route_name(value) for value in protocol["provider_aliases"]
    }
    if _normalized_route_name(record.get("response_provider")) not in allowed_providers:
        raise RoutingProvenanceError("control response used an unexpected provider")


def _routing_summary(
    path: str | Path, protocol: dict[str, Any], protocol_hash: str
) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        request_id = row.get("request_id")
        if isinstance(request_id, str):
            latest[request_id] = row
    models: set[str] = set()
    providers: set[str] = set()
    validated = 0
    for row in latest.values():
        if not generation_is_complete(row):
            continue
        record = row.get("routing_provenance")
        _validate_routing_record(record, protocol, protocol_hash)
        validated += 1
        models.add(str(record["response_model"]))
        providers.add(str(record["response_provider"]))
    return {
        "validated_successful_rows": validated,
        "response_models": sorted(models),
        "response_providers": sorted(providers),
    }


def validate_generation_routing_metadata(
    generations_path: str | Path,
    metadata: dict[str, Any],
    *,
    expected_protocol: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Validate a routed generation sidecar against every durable success row."""
    record = metadata.get("routing_provenance")
    if record is None:
        if expected_protocol is not None:
            raise RoutingProvenanceError(
                "control generation metadata lacks routing provenance"
            )
        return None
    if not isinstance(record, dict):
        raise RoutingProvenanceError("invalid generation routing metadata")
    protocol = record.get("protocol")
    protocol_hash = record.get("sha256")
    if not isinstance(protocol, dict) or not isinstance(protocol_hash, str):
        raise RoutingProvenanceError("invalid generation routing protocol seal")
    if stable_hash(protocol) != protocol_hash:
        raise RoutingProvenanceError("generation routing-protocol seal mismatch")
    if expected_protocol is not None and protocol != expected_protocol:
        raise RoutingProvenanceError(
            "generation routing protocol disagrees with the active configuration"
        )
    summary = _routing_summary(generations_path, protocol, protocol_hash)
    for field, value in summary.items():
        if record.get(field) != value:
            raise RoutingProvenanceError(
                f"generation routing metadata {field} does not match row provenance"
            )
    return record


def generation_is_complete(row: dict[str, Any]) -> bool:
    """Whether a row represents a final model outcome rather than a broken stream."""
    return row.get("status") == "ok" and row.get("finish_reason") not in {
        None,
        "abort",
    }


def scoreable_generation_view(
    row: dict[str, Any],
) -> tuple[str, bool, bool]:
    """Return visible text, effective truncation, and whether raw text was recovered.

    OpenRouter can return a markerless final answer in ``delta.content`` while
    reporting its internal reasoning only through usage accounting. Artifacts
    written before the routed-content parser was enabled classified that text
    as an unclosed local-vLLM reasoning block. A validated control route makes
    the captured raw content safe to recover without changing sealed bytes.
    """
    visible = str(row.get("visible_output") or "")
    truncated = bool(row.get("truncated"))
    routing = row.get("routing_provenance")
    raw = str(row.get("raw_output") or "")
    if (
        not visible.strip()
        and isinstance(routing, dict)
        and routing.get("validated") is True
        and raw.strip()
    ):
        return raw.strip(), row.get("finish_reason") == "length", True
    return visible, truncated, False


def _read_resumable_status(
    path: str | Path,
    *,
    expected_request_ids: set[str] | None = None,
    expected_manifest_sha256: str | None = None,
    expected_routing_protocol: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Return latest statuses, downgrading transport-incomplete legacy rows.

    Older samplers could write an externally aborted stream as ``status=ok``.
    Keep the artifact append-only, but make that request pending on resume.
    A missing finish-reason field is likewise not proof of a final outcome.
    When manifest expectations are supplied, every durable row must also prove
    that it belongs to this exact request set before it can suppress new work.
    """
    path = Path(path)
    if not path.exists():
        return {}
    result: dict[str, str] = {}
    unknown: set[str] = set()
    manifest_mismatches = 0
    routing_protocol_hash = (
        stable_hash(expected_routing_protocol)
        if expected_routing_protocol is not None
        else None
    )
    for row in read_jsonl(path):
        request_id = row.get("request_id")
        status = row.get("status")
        if not isinstance(request_id, str):
            unknown.add(str(request_id))
            continue
        if expected_request_ids is not None and request_id not in expected_request_ids:
            unknown.add(request_id)
            continue
        if not isinstance(status, str):
            raise RuntimeError(f"generation row {request_id} has no string status")
        if (
            expected_manifest_sha256 is not None
            and row.get("manifest_sha256") != expected_manifest_sha256
        ):
            manifest_mismatches += 1
        if status == "ok" and not generation_is_complete(row):
            status = "error"
        if status == "ok" and expected_routing_protocol is not None:
            assert routing_protocol_hash is not None
            _validate_routing_record(
                row.get("routing_provenance"),
                expected_routing_protocol,
                routing_protocol_hash,
            )
        result[request_id] = status
    if unknown or manifest_mismatches:
        raise RuntimeError(
            "existing generation snapshot failed provenance validation: "
            f"{len(unknown)} unknown IDs, "
            f"{manifest_mismatches} manifest-hash mismatches"
        )
    return result


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _model_dump(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return value
    return str(value)


def split_reasoning(
    content: str, separate_reasoning: str, thinking_enabled: bool
) -> tuple[str, str, bool]:
    """Return (reasoning, visible, reasoning_closed).

    Without a vLLM reasoning parser, generation starts inside an already-open
    `<think>` block, so the response often contains only the closing tag.
    """
    if separate_reasoning:
        return separate_reasoning, content.strip(), True
    if "</think>" in content:
        reasoning, visible = content.split("</think>", 1)
        reasoning = reasoning.removeprefix("<think>")
        return reasoning, visible.strip(), True
    if thinking_enabled:
        return content.removeprefix("<think>"), "", False
    return "", content.strip(), True


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, IncompleteStreamError):
        return True
    if isinstance(
        exc,
        (
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.RateLimitError,
            openai.InternalServerError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500
    # Streaming providers can surface an upstream idle timeout as a base
    # APIError without an HTTP status after the response has already started.
    return isinstance(exc, openai.APIError)


class TokenCounter:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.lock = threading.Lock()

    def __call__(self, text: str) -> int:
        if not text:
            return 0
        with self.lock:
            return len(self.tokenizer.encode(text, add_special_tokens=False))


class OpenAICompatibleSampler:
    def __init__(
        self,
        model_config: dict[str, Any],
        token_counter: Callable[[str], int],
    ):
        self.config = model_config
        self.model = model_config["served_model"]
        self.token_counter = token_counter
        self.routing_protocol = generation_routing_protocol(model_config)
        request_headers = model_config.get("request_headers")
        if request_headers is not None and not isinstance(request_headers, dict):
            raise ValueError("model.request_headers must be a mapping")
        self.client = OpenAI(
            api_key=resolve_secret(model_config),
            base_url=resolve_base_url(model_config),
            timeout=float(model_config["request_timeout_seconds"]),
            max_retries=0,
            default_headers=copy.deepcopy(request_headers) if request_headers else None,
        )

    def _extra_body(self, generation: dict[str, Any]) -> dict[str, Any]:
        extra_body: dict[str, Any] = {}
        if self.config.get("send_chat_template_kwargs", True):
            extra_body["chat_template_kwargs"] = {
                "reasoning_effort": generation["reasoning_effort"],
                "enable_thinking": generation["enable_thinking"],
            }
        configured = self.config.get("request_extra_body") or {}
        if not isinstance(configured, dict):
            raise ValueError("model.request_extra_body must be a mapping")
        for key, value in configured.items():
            if key in extra_body:
                raise ValueError(
                    f"model.request_extra_body must not override generated field {key!r}"
                )
            extra_body[key] = copy.deepcopy(value)
        return extra_body

    def sample(self, request: dict[str, Any]) -> dict[str, Any]:
        generation = request["generation"]
        started_epoch = time.time()
        started_at = utc_now()
        last_error: BaseException | None = None
        max_attempts = int(self.config["max_attempts"])

        for attempt in range(1, max_attempts + 1):
            request_started = time.perf_counter()
            first_piece: float | None = None
            last_piece: float | None = None
            piece_count = 0
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            finish_reason: str | None = None
            usage: Any = None
            response_models: set[str] = set()
            response_providers: set[str] = set()
            response_ids: set[str] = set()
            openrouter_metadata: dict[str, Any] | None = None
            try:
                extra_body = self._extra_body(generation)
                stream = self.client.chat.completions.create(
                    model=self.model,
                    messages=request["messages"],
                    temperature=generation["temperature"],
                    top_p=generation["top_p"],
                    n=generation.get("n", 1),
                    frequency_penalty=generation.get("frequency_penalty", 0.0),
                    presence_penalty=generation.get("presence_penalty", 0.0),
                    max_tokens=generation["max_completion_tokens"],
                    seed=generation["seed"],
                    stream=True,
                    stream_options={"include_usage": True},
                    extra_body=extra_body,
                )
                for chunk in stream:
                    now = time.perf_counter()
                    chunk_data = _model_dump(chunk)
                    if isinstance(chunk_data, dict):
                        if chunk_data.get("model"):
                            response_models.add(str(chunk_data["model"]))
                        if chunk_data.get("provider"):
                            response_providers.add(str(chunk_data["provider"]))
                        if chunk_data.get("id"):
                            response_ids.add(str(chunk_data["id"]))
                        metadata = chunk_data.get("openrouter_metadata")
                        if isinstance(metadata, dict):
                            openrouter_metadata = metadata
                            endpoints = metadata.get("endpoints") or {}
                            for endpoint in endpoints.get("available") or []:
                                if not isinstance(endpoint, dict) or not endpoint.get(
                                    "selected"
                                ):
                                    continue
                                if endpoint.get("model"):
                                    response_models.add(str(endpoint["model"]))
                                if endpoint.get("provider"):
                                    response_providers.add(str(endpoint["provider"]))
                    if getattr(chunk, "usage", None) is not None:
                        usage = chunk.usage
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.finish_reason is not None:
                        finish_reason = str(choice.finish_reason)
                    delta = choice.delta
                    content = getattr(delta, "content", None) or ""
                    reasoning = getattr(delta, "reasoning_content", None) or ""
                    if content:
                        content_parts.append(content)
                    if reasoning:
                        reasoning_parts.append(reasoning)
                    if content or reasoning:
                        if first_piece is None:
                            first_piece = now
                        last_piece = now
                        piece_count += 1

                if finish_reason is None or finish_reason == "abort":
                    raise IncompleteStreamError(
                        "stream ended without a final model outcome "
                        f"(finish_reason={finish_reason!r})"
                    )

                ended_perf = time.perf_counter()
                raw_content = "".join(content_parts)
                separate_reasoning = "".join(reasoning_parts)
                parse_as_local_thinking = bool(generation["enable_thinking"]) and not bool(
                    self.config.get("response_content_is_visible", False)
                )
                reasoning, visible, reasoning_closed = split_reasoning(
                    raw_content,
                    separate_reasoning,
                    parse_as_local_thinking,
                )
                usage_dict = _model_dump(usage) or {}
                completion_tokens = usage_dict.get("completion_tokens")
                if completion_tokens is None:
                    completion_tokens = self.token_counter(reasoning) + self.token_counter(visible)
                prompt_tokens = usage_dict.get("prompt_tokens", request["prompt_tokens_preflight"])
                total_seconds = ended_perf - request_started
                ttft = None if first_piece is None else first_piece - request_started
                stream_seconds = (
                    None
                    if first_piece is None or last_piece is None
                    else max(0.0, last_piece - first_piece)
                )
                reasoning_tokens = self.token_counter(reasoning)
                visible_tokens = self.token_counter(visible)
                ended_epoch = time.time()
                result = {
                    "schema_version": 1,
                    "request_id": request["request_id"],
                    "benchmark": request["benchmark"],
                    "example_id": request["example_id"],
                    "repeat_index": request["repeat_index"],
                    "status": "ok",
                    "attempts": attempt,
                    "started_at": started_at,
                    "ended_at": utc_now(),
                    "started_epoch": started_epoch,
                    "ended_epoch": ended_epoch,
                    "model": self.model,
                    "raw_output": raw_content,
                    "reasoning_output": reasoning,
                    "visible_output": visible,
                    "reasoning_closed": reasoning_closed,
                    "finish_reason": finish_reason,
                    "truncated": finish_reason == "length" or not reasoning_closed,
                    "usage": usage_dict,
                    "tokens": {
                        "prompt": int(prompt_tokens),
                        "completion": int(completion_tokens),
                        "reasoning_estimate": reasoning_tokens,
                        "visible_estimate": visible_tokens,
                    },
                    "timing": {
                        "total_seconds": total_seconds,
                        "ttft_seconds": ttft,
                        "stream_seconds": stream_seconds,
                        "stream_piece_count": piece_count,
                        "wall_output_tokens_per_second": (
                            completion_tokens / total_seconds if total_seconds > 0 else None
                        ),
                        "stream_decode_tokens_per_second": (
                            completion_tokens / stream_seconds
                            if stream_seconds is not None and stream_seconds > 0
                            else None
                        ),
                        "mean_inter_token_latency_seconds": (
                            stream_seconds / (completion_tokens - 1)
                            if stream_seconds is not None
                            and stream_seconds > 0
                            and completion_tokens > 1
                            else None
                        ),
                    },
                    "generation": generation,
                }
                if self.routing_protocol is not None:
                    protocol_hash = stable_hash(self.routing_protocol)
                    allowed_models = set(self.routing_protocol["model_aliases"])
                    if not response_models or not response_models <= allowed_models:
                        raise RoutingProvenanceError(
                            "control response model provenance is missing or unexpected: "
                            + ", ".join(sorted(response_models) or ["missing"])
                        )
                    allowed_providers = {
                        _normalized_route_name(value)
                        for value in self.routing_protocol["provider_aliases"]
                    }
                    normalized_providers = {
                        _normalized_route_name(value) for value in response_providers
                    }
                    if len(normalized_providers) != 1 or not (
                        normalized_providers <= allowed_providers
                    ):
                        raise RoutingProvenanceError(
                            "control response provider provenance is missing or unexpected: "
                            + ", ".join(sorted(response_providers) or ["missing"])
                        )
                    versioned_models = sorted(
                        response_models - {self.routing_protocol["expected_model"]}
                    )
                    response_model = (
                        versioned_models[0]
                        if versioned_models
                        else self.routing_protocol["expected_model"]
                    )
                    result["routing_provenance"] = {
                        "requested_model": self.routing_protocol["requested_model"],
                        "response_model": response_model,
                        "response_provider": sorted(response_providers)[0],
                        "response_ids": sorted(response_ids),
                        "provider_preferences": copy.deepcopy(
                            self.routing_protocol["provider_preferences"]
                        ),
                        "openrouter_metadata": openrouter_metadata,
                        "protocol_sha256": protocol_hash,
                        "validated": True,
                    }
                    _validate_routing_record(
                        result["routing_provenance"],
                        self.routing_protocol,
                        protocol_hash,
                    )
                return result
            except BaseException as exc:
                last_error = exc
                if not _retryable(exc) or attempt == max_attempts:
                    break
                time.sleep(min(2 ** (attempt - 1), 8))

        result = {
            "schema_version": 1,
            "request_id": request["request_id"],
            "benchmark": request["benchmark"],
            "example_id": request["example_id"],
            "repeat_index": request["repeat_index"],
            "status": "error",
            "attempts": attempt,
            "started_at": started_at,
            "ended_at": utc_now(),
            "started_epoch": started_epoch,
            "ended_epoch": time.time(),
            "error_type": type(last_error).__name__ if last_error else "UnknownError",
            "error": str(last_error) if last_error else "unknown sampling failure",
            "generation": generation,
        }
        if self.routing_protocol is not None:
            result["routing_provenance"] = {
                "requested_model": self.routing_protocol["requested_model"],
                "provider_preferences": copy.deepcopy(
                    self.routing_protocol["provider_preferences"]
                ),
                "protocol_sha256": stable_hash(self.routing_protocol),
                "validated": False,
            }
        return result


def _bounded_results(
    sampler: OpenAICompatibleSampler,
    requests: Iterator[dict[str, Any]],
    concurrency: int,
) -> Iterator[dict[str, Any]]:
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="glm-eval") as executor:
        pending: dict[Future[dict[str, Any]], None] = {}

        def fill() -> None:
            while len(pending) < concurrency:
                try:
                    request = next(requests)
                except StopIteration:
                    return
                pending[executor.submit(sampler.sample, request)] = None

        fill()
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                pending.pop(future)
                yield future.result()
            fill()


def _validate_previous_output_seal(
    metadata: dict[str, Any], output_path: Path
) -> None:
    """Refuse to silently reseal changed bytes from any previously sealed run."""
    sealed_sha256 = metadata.get("output_sha256")
    if sealed_sha256 is None:  # Compatibility with artifacts predating seals.
        return
    if not output_path.is_file():
        raise RuntimeError(
            f"sealed generation artifact is missing; refusing resume: {output_path}"
        )
    if sha256_file(output_path) != sealed_sha256:
        raise RuntimeError(
            "sealed generation artifact has changed; choose a new run directory "
            "or restore the recorded bytes instead of silently resealing it"
        )


def generate(
    config: dict[str, Any],
    benchmark_config: dict[str, Any],
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    concurrency: int | None = None,
    request_limit: int | None = None,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    manifest_path = Path(manifest_path)
    output_path = Path(output_path)
    concurrency = int(concurrency or benchmark_config["concurrency"])
    routing_protocol = generation_routing_protocol(config["model"])
    routing_protocol_hash = (
        stable_hash(routing_protocol) if routing_protocol is not None else None
    )
    if request_limit is not None and request_limit <= 0:
        raise ValueError("request_limit must be positive")
    manifest_sha256 = sha256_file(manifest_path)
    metadata_path = output_path.with_suffix(output_path.suffix + ".meta.json")
    previous_metadata: dict[str, Any] = {}
    if output_path.exists() and not metadata_path.is_file():
        raise RuntimeError(
            "existing generation rows lack metadata; choose a new generation path "
            "instead of appending to an unproven artifact"
        )
    if metadata_path.exists():
        previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        previous_hash = previous_metadata.get("manifest_sha256")
        if previous_hash and previous_hash != manifest_sha256:
            raise RuntimeError(
                "generation artifact belongs to a different manifest; choose a new run directory"
            )
        _validate_previous_output_seal(previous_metadata, output_path)
        previous_routing = previous_metadata.get("routing_provenance")
        if routing_protocol is not None:
            if (
                not isinstance(previous_routing, dict)
                or previous_routing.get("protocol") != routing_protocol
                or previous_routing.get("sha256") != routing_protocol_hash
            ):
                raise RoutingProvenanceError(
                    "existing control generation uses a different routing protocol"
                )
        elif previous_routing is not None:
            raise RoutingProvenanceError(
                "existing routed generation cannot resume under a local model config"
            )
    discarded_incomplete_tail_bytes = 0
    if (
        previous_metadata.get("complete") is not True
        and previous_metadata.get("output_sha256") is None
    ):
        discarded_incomplete_tail_bytes = truncate_incomplete_jsonl_tail(output_path)

    manifest_request_ids: list[str] = []
    manifest_request_id_set: set[str] = set()
    for request in read_jsonl(manifest_path):
        request_id = request.get("request_id")
        if not isinstance(request_id, str):
            raise RuntimeError("manifest contains a non-string request ID")
        if request_id in manifest_request_id_set:
            raise RuntimeError(f"manifest contains duplicate request ID: {request_id}")
        manifest_request_ids.append(request_id)
        manifest_request_id_set.add(request_id)
    prior = _read_resumable_status(
        output_path,
        expected_request_ids=manifest_request_id_set,
        expected_manifest_sha256=manifest_sha256,
        expected_routing_protocol=routing_protocol,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["tokenizer_path"], trust_remote_code=True, local_files_only=True
    )
    sampler = OpenAICompatibleSampler(config["model"], TokenCounter(tokenizer))

    total = len(manifest_request_ids)
    scope_total = min(total, request_limit) if request_limit is not None else total
    pending_count = sum(
        prior.get(request["request_id"]) != "ok"
        for index, request in enumerate(read_jsonl(manifest_path))
        if request_limit is None or index < request_limit
    )

    def pending_requests() -> Iterator[dict[str, Any]]:
        for index, request in enumerate(read_jsonl(manifest_path)):
            if request_limit is not None and index >= request_limit:
                break
            if prior.get(request["request_id"]) == "ok":
                continue
            yield request

    started_epoch = time.time()
    run_id = datetime.fromtimestamp(started_epoch, timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    runs = list(previous_metadata.get("runs", []))
    runs.append(
        {
            "run_id": run_id,
            "started_at": datetime.fromtimestamp(started_epoch, timezone.utc).isoformat(),
            "concurrency": concurrency,
            "requested": pending_count,
            "request_prefix_limit": request_limit,
            "discarded_incomplete_tail_bytes": discarded_incomplete_tail_bytes,
            "status": "in_progress",
        }
    )
    in_progress_metadata = {
            "schema_version": 1,
            "benchmark": benchmark_config["name"],
            "manifest_path": str(manifest_path.resolve()),
            "manifest_sha256": manifest_sha256,
            "output_path": str(output_path.resolve()),
            "runs": runs,
            "complete": False,
        }
    if routing_protocol is not None:
        in_progress_metadata["routing_provenance"] = {
            "protocol": routing_protocol,
            "sha256": routing_protocol_hash,
            "status": "in_progress",
        }
    atomic_write_json(metadata_path, in_progress_metadata)
    ok = 0
    errors = 0
    with JsonlAppender(output_path) as writer:
        for completed, result in enumerate(
            _bounded_results(sampler, iter(pending_requests()), concurrency), 1
        ):
            result["manifest_sha256"] = manifest_sha256
            result["run_id"] = run_id
            result["configured_concurrency"] = concurrency
            writer.append(result)
            if result["status"] == "ok":
                ok += 1
            else:
                errors += 1
            if completed == 1 or completed % 10 == 0:
                print(
                    f"[{result['benchmark']}] completed={completed}/{pending_count} "
                    f"ok={ok} errors={errors}",
                    flush=True,
                )

    final_status = _read_resumable_status(
        output_path,
        expected_request_ids=manifest_request_id_set,
        expected_manifest_sha256=manifest_sha256,
        expected_routing_protocol=routing_protocol,
    )
    total_ok = sum(status == "ok" for status in final_status.values())
    total_errors = sum(status != "ok" for status in final_status.values())
    scope_ids = (
        manifest_request_ids
        if request_limit is None
        else manifest_request_ids[:request_limit]
    )
    scope_ok = sum(final_status.get(request_id) == "ok" for request_id in scope_ids)
    scope_errors = sum(
        request_id in final_status and final_status[request_id] != "ok"
        for request_id in scope_ids
    )
    scope_complete = scope_ok == scope_total and scope_errors == 0
    runs[-1].update(
        {
            "ended_at": utc_now(),
            "wall_seconds": time.time() - started_epoch,
            "successful": ok,
            "errors": errors,
            "status": "complete" if errors == 0 and scope_complete else "errors",
        }
    )
    metadata = {
        "schema_version": 1,
        "benchmark": benchmark_config["name"],
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "output_path": str(output_path.resolve()),
        "output_sha256": sha256_file(output_path),
        "concurrency": concurrency,
        "started_at": datetime.fromtimestamp(started_epoch, timezone.utc).isoformat(),
        "ended_at": utc_now(),
        "stage_wall_seconds": time.time() - started_epoch,
        "requests_in_manifest": total,
        "request_prefix_limit": request_limit,
        "requests_in_scope": scope_total,
        "requests_attempted_this_run": pending_count,
        "successful_this_run": ok,
        "errors_this_run": errors,
        "successful_in_scope": scope_ok,
        "errors_in_scope": scope_errors,
        "scope_complete": scope_complete,
        "successful_total": total_ok,
        "errors_total": total_errors,
        "complete": total_ok == total and total_errors == 0,
        "runs": runs,
    }
    if routing_protocol is not None:
        assert routing_protocol_hash is not None
        metadata["routing_provenance"] = {
            "protocol": routing_protocol,
            "sha256": routing_protocol_hash,
            "status": "complete" if metadata["complete"] else "incomplete",
            **_routing_summary(output_path, routing_protocol, routing_protocol_hash),
        }
    atomic_write_json(metadata_path, metadata)
    return metadata
