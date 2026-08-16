from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ConfigError(f"unsupported or missing schema_version in {path}")
    for required in ("data_root", "model", "judges", "benchmarks"):
        if required not in config:
            raise ConfigError(f"missing required config key: {required}")
    config["_config_path"] = str(path)
    suite_config(config)
    return config


def suite_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return and validate the configured campaign boundary.

    Configurations created before suite boundaries were explicit remain usable:
    all configured benchmarks are then treated as required. Production configs
    should always provide ``suite`` so optional adapters do not accidentally
    become completion criteria.
    """
    benchmarks = config.get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks:
        raise ConfigError("benchmarks must be a non-empty mapping")
    raw = config.get("suite") or {}
    if not isinstance(raw, dict):
        raise ConfigError("suite must be a mapping")
    required = raw.get("required_benchmarks", list(benchmarks))
    optional = raw.get("optional_benchmarks", [])
    matched = raw.get("matched_benchmarks", required)
    for field, value in (
        ("required_benchmarks", required),
        ("optional_benchmarks", optional),
        ("matched_benchmarks", matched),
    ):
        if (
            not isinstance(value, list)
            or any(not isinstance(name, str) or not name for name in value)
            or len(set(value)) != len(value)
        ):
            raise ConfigError(f"suite.{field} must be a duplicate-free list of names")
        unknown = [name for name in value if name not in benchmarks]
        if unknown:
            raise ConfigError(
                f"suite.{field} contains unknown benchmarks: {', '.join(unknown)}"
            )
    if not required:
        raise ConfigError("suite.required_benchmarks must not be empty")
    overlap = sorted(set(required) & set(optional))
    if overlap:
        raise ConfigError(
            "suite required and optional benchmarks overlap: " + ", ".join(overlap)
        )
    unmatched = [name for name in matched if name not in required]
    if unmatched:
        raise ConfigError(
            "suite.matched_benchmarks must be required benchmarks: "
            + ", ".join(unmatched)
        )
    role = raw.get("role", "self_served")
    if role not in {"self_served", "control", "optional_extended"}:
        raise ConfigError(f"unsupported suite.role: {role!r}")
    return {
        "name": str(raw.get("name") or "configured_suite"),
        "role": role,
        "report_title": str(raw.get("report_title") or "GLM-5.2 evaluation campaign"),
        "required_benchmarks": list(required),
        "optional_benchmarks": list(optional),
        "matched_benchmarks": list(matched),
    }


def default_benchmarks(config: dict[str, Any]) -> list[str]:
    return suite_config(config)["required_benchmarks"]


def benchmark_config(config: dict[str, Any], name: str) -> dict[str, Any]:
    try:
        value = copy.deepcopy(config["benchmarks"][name])
    except KeyError as exc:
        known = ", ".join(sorted(config.get("benchmarks", {})))
        raise ConfigError(f"unknown benchmark {name!r}; choose from: {known}") from exc
    value["name"] = name
    return value


def resolve_secret(config: dict[str, Any], *, required: bool = True) -> str | None:
    env_name = config.get("api_key_env")
    value = os.environ.get(env_name, "") if env_name else ""
    value = value or config.get("api_key_default")
    if required and not value:
        raise ConfigError(f"set {env_name} before running this stage")
    return value


def resolve_base_url(config: dict[str, Any]) -> str:
    env_name = config.get("base_url_env")
    value = os.environ.get(env_name, "") if env_name else ""
    value = value or config.get("base_url") or config.get("base_url_default")
    if not value:
        raise ConfigError(f"no base URL configured (environment: {env_name})")
    return str(value).rstrip("/")


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe config snapshot without secret values."""
    snapshot = copy.deepcopy(config)
    snapshot.pop("_config_path", None)
    return json.loads(json.dumps(snapshot))
