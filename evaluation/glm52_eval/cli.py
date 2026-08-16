from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .campaign import build_campaign_report
from .config import benchmark_config, default_benchmarks, load_config, suite_config
from .manifest import build_manifest, reuse_manifests
from .pilot import validate_pilot
from .progress import build_progress
from .report import build_report
from .sampler import generate
from .scoring import preflight_judges, score


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "glm52_awq_32k_high.example.yaml"
)


def _paths(run_dir: Path, benchmark: str) -> dict[str, Path]:
    root = run_dir.resolve() / benchmark
    return {
        "root": root,
        "manifest": root / "manifest.jsonl",
        "generations": root / "generations.jsonl",
        "scores": root / "scores.jsonl",
        "report": root / "report",
    }


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Four-stage GLM-5.2 evaluation over OpenAI-compatible APIs"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="stage", required=True)

    suite_benchmarks = subparsers.add_parser(
        "suite-benchmarks", help="print the configuration's required benchmark suite"
    )
    suite_benchmarks.add_argument("--plain", action="store_true")

    reuse = subparsers.add_parser(
        "reuse-manifests", help="copy sealed manifests into a matched control run"
    )
    reuse.add_argument("--source-run-dir", type=Path, required=True)
    reuse.add_argument("--run-dir", type=Path, required=True)
    reuse.add_argument("--benchmarks", nargs="+")

    manifest = subparsers.add_parser("manifest", help="stage 1: build a deterministic request manifest")
    manifest.add_argument("--benchmark", required=True)
    manifest.add_argument("--run-dir", type=Path, required=True)
    manifest.add_argument("--limit", type=int)
    manifest.add_argument("--global-seed", type=int, default=20260810)
    manifest.add_argument("--force", action="store_true")

    generation = subparsers.add_parser("generate", help="stage 2: query the local GLM service")
    generation.add_argument("--benchmark", required=True)
    generation.add_argument("--run-dir", type=Path, required=True)
    generation.add_argument("--concurrency", type=int)
    generation.add_argument(
        "--request-limit",
        type=int,
        help="generate only the first N manifest requests (resumable pilot prefix)",
    )

    pilot = subparsers.add_parser(
        "pilot-check", help="validate a generated manifest prefix before a full campaign"
    )
    pilot.add_argument("--benchmark", required=True)
    pilot.add_argument("--run-dir", type=Path, required=True)
    pilot.add_argument("--requests", type=int, default=30)
    pilot.add_argument("--max-truncations", type=int, default=1)

    progress = subparsers.add_parser(
        "progress", help="summarize live append-only generation progress by request ID"
    )
    progress.add_argument("--benchmark", required=True)
    progress.add_argument("--run-dir", type=Path, required=True)

    scoring = subparsers.add_parser("score", help="stage 3: exact-score or externally judge")
    scoring.add_argument("--benchmark", required=True)
    scoring.add_argument("--run-dir", type=Path, required=True)
    scoring.add_argument("--concurrency", type=int)

    report = subparsers.add_parser("report", help="stage 4: aggregate quality and speed")
    report.add_argument("--benchmark", required=True)
    report.add_argument("--run-dir", type=Path, required=True)
    report.add_argument("--audit-examples", type=int, default=50)

    campaign = subparsers.add_parser(
        "campaign-report", help="combine completed benchmark reports"
    )
    campaign.add_argument("--run-dir", type=Path, required=True)
    campaign.add_argument("--output-dir", type=Path)
    campaign.add_argument("--benchmarks", nargs="+")
    campaign.add_argument(
        "--require-complete-suite",
        action="store_true",
        help="reject selected subsets instead of emitting an interim PARTIAL report",
    )

    judge_preflight = subparsers.add_parser(
        "judge-preflight", help="validate judge credentials, routes, and parsers"
    )
    judge_preflight.add_argument(
        "--judges", nargs="+", choices=("reasoning", "simpleqa"), required=True
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.stage == "suite-benchmarks":
        if args.plain:
            print("\n".join(default_benchmarks(config)))
            return 0
        _print(
            {
                "suite": suite_config(config),
                "benchmarks": default_benchmarks(config),
            }
        )
        return 0
    if args.stage == "reuse-manifests":
        _print(
            reuse_manifests(
                config,
                args.source_run_dir,
                args.run_dir,
                benchmarks=args.benchmarks,
            )
        )
        return 0
    if args.stage == "judge-preflight":
        _print(preflight_judges(config, args.judges))
        return 0
    if args.stage == "campaign-report":
        output_dir = args.output_dir or args.run_dir / "campaign_report"
        result = build_campaign_report(
            config,
            args.run_dir,
            output_dir,
            benchmarks=args.benchmarks,
            require_complete_suite=args.require_complete_suite,
        )
        _print(result)
        return 0
    spec = benchmark_config(config, args.benchmark)
    paths = _paths(args.run_dir, args.benchmark)
    paths["root"].mkdir(parents=True, exist_ok=True)

    if args.stage == "manifest":
        result = build_manifest(
            config,
            args.benchmark,
            paths["manifest"],
            limit=args.limit,
            global_seed=args.global_seed,
            force=args.force,
        )
        _print(result)
        return 0
    if args.stage == "generate":
        result = generate(
            config,
            spec,
            paths["manifest"],
            paths["generations"],
            concurrency=args.concurrency,
            request_limit=args.request_limit,
        )
        _print(result)
        return 0 if result["scope_complete"] else 2
    if args.stage == "pilot-check":
        result = validate_pilot(
            paths["manifest"],
            paths["generations"],
            paths["root"] / "pilot.json",
            requests=args.requests,
            max_truncations=args.max_truncations,
        )
        _print(result)
        return 0 if result["passed"] else 3
    if args.stage == "progress":
        result = build_progress(spec, paths["manifest"], paths["generations"])
        _print(result)
        return 0
    if args.stage == "score":
        result = score(
            config,
            spec,
            paths["manifest"],
            paths["generations"],
            paths["scores"],
            concurrency=args.concurrency,
        )
        _print(result)
        return 0 if result["complete"] else 2
    if args.stage == "report":
        result = build_report(
            config,
            spec,
            paths["manifest"],
            paths["generations"],
            paths["scores"],
            paths["report"],
            audit_examples=args.audit_examples,
        )
        _print(result)
        return 0
    raise AssertionError(args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
