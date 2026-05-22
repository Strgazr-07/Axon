"""CLI entrypoint for axon benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from axon.benchmark.runner import BenchmarkReport, BenchmarkRunner, render_report
from axon.benchmark.suite import get_suite, get_task


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="axon benchmark runner.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run benchmark suite.")
    run_parser.add_argument("--suite", default="full", choices=["full", "code", "analysis", "quick"])
    run_parser.add_argument("--task", default=None, help="Run a single task id.")
    run_parser.add_argument("--runs", type=int, default=5)
    run_parser.add_argument("--small-model", default="groq/llama-3.3-70b-versatile")
    run_parser.add_argument("--large-model", default="gpt-4o")
    run_parser.add_argument("--judge-model", default=None)
    run_parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="Explicit config spec; can be repeated. Example: raw/gpt-4o-mini",
    )
    run_parser.add_argument("--no-high", action="store_true", help="Exclude mesh HIGH config.")
    run_parser.add_argument("--json-out", default=None, help="Write report JSON to this path.")
    run_parser.add_argument("--quiet", action="store_true")

    compare_parser = subparsers.add_parser("compare", help="Compare two configurations.")
    compare_parser.add_argument("--a", required=True, help="Config spec A.")
    compare_parser.add_argument("--b", required=True, help="Config spec B.")
    compare_parser.add_argument("--suite", default="full", choices=["full", "code", "analysis", "quick"])
    compare_parser.add_argument("--task", default=None, help="Run a single task id.")
    compare_parser.add_argument("--runs", type=int, default=5)
    compare_parser.add_argument("--small-model", default="groq/llama-3.3-70b-versatile")
    compare_parser.add_argument("--large-model", default="gpt-4o")
    compare_parser.add_argument("--judge-model", default=None)
    compare_parser.add_argument("--json-out", default=None, help="Write report JSON to this path.")
    compare_parser.add_argument("--quiet", action="store_true")

    return parser


async def run_command(args: argparse.Namespace) -> BenchmarkReport:
    runner = BenchmarkRunner(
        small_model=args.small_model,
        large_model=args.large_model,
        judge_model=args.judge_model,
    )
    tasks = [get_task(args.task)] if args.task else get_suite(args.suite)
    if args.config:
        configs = [runner.parse_config(spec) for spec in args.config]
    else:
        configs = runner.default_configs(include_high=not args.no_high)
    return await runner.run(tasks=tasks, configs=configs, runs=args.runs, progress=not args.quiet)


async def compare_command(args: argparse.Namespace) -> BenchmarkReport:
    runner = BenchmarkRunner(
        small_model=args.small_model,
        large_model=args.large_model,
        judge_model=args.judge_model,
    )
    tasks = [get_task(args.task)] if args.task else get_suite(args.suite)
    configs = [runner.parse_config(args.a), runner.parse_config(args.b)]
    return await runner.run(tasks=tasks, configs=configs, runs=args.runs, progress=not args.quiet)


def _print_compare_delta(report: BenchmarkReport, a: str, b: str) -> None:
    summaries = {item.config_spec: item for item in report.config_summaries}
    left = summaries.get(a)
    right = summaries.get(b)
    if not left or not right:
        print("Could not compute compare delta; one config missing from summary.")
        return

    quality_delta = right.quality_mean - left.quality_mean
    cost_delta = right.cost_mean - left.cost_mean
    time_delta = right.wall_time_ms_mean - left.wall_time_ms_mean

    print("\nCOMPARISON")
    print(
        f"A={a}\n"
        f"B={b}\n"
        f"Quality delta (B-A): {quality_delta:+.3f}\n"
        f"Cost delta (B-A): ${cost_delta:+.6f}\n"
        f"Time delta (B-A): {time_delta:+.0f}ms"
    )


def _write_json(path: str | None, report: BenchmarkReport) -> None:
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"\nSaved report JSON: {out}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        report = asyncio.run(run_command(args))
        print(render_report(report))
        _write_json(args.json_out, report)
        return 0

    if args.command == "compare":
        report = asyncio.run(compare_command(args))
        print(render_report(report))
        _print_compare_delta(report, args.a, args.b)
        _write_json(args.json_out, report)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
