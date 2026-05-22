"""
axon Boost CLI — compare a model's raw performance vs boosted.

Usage:
    python -m axon.boost_cli ollama/qwen2.5:1.5b
    python -m axon.boost_cli ollama/qwen2.5:1.5b --tasks code-001 analysis-001
    python -m axon.boost_cli ollama/qwen2.5:1.5b --planner groq/llama-3.3-70b-versatile
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="axon.boost_cli",
        description="Compare raw model vs axon-boosted performance.",
    )
    parser.add_argument("model", help="Target model to boost (e.g., ollama/qwen2.5:1.5b)")
    parser.add_argument(
        "--planner",
        default=None,
        help="Optional larger model for planning (enables tiered routing)",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["code-001", "code-003", "analysis-001"],
        help="Task IDs to benchmark",
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="Reference large model to compare against (e.g., groq/llama-3.3-70b-versatile)",
    )
    parser.add_argument(
        "--accuracy",
        default="FAST",
        choices=["FAST", "STANDARD", "HIGH", "MAXIMUM"],
        help="Accuracy profile to use for mesh runs",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of runs per config (default: 1)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Save JSON report to this path",
    )
    return parser.parse_args()


async def main() -> None:
    args = _parse_args()

    # Late imports so CLI help is fast
    from dotenv import load_dotenv
    load_dotenv()

    from axon.benchmark.runner import BenchmarkRunner, BenchmarkConfig, render_report
    from axon.benchmark.suite import get_task

    print()
    print("🚀 axon Boost")
    print("═" * 60)
    print(f"  Target model:   {args.model}")
    if args.planner:
        print(f"  Planner model:  {args.planner}")
    if args.reference:
        print(f"  Reference model: {args.reference}")
    print(f"  Tasks:          {', '.join(args.tasks)}")
    print(f"  Accuracy:       {args.accuracy}")
    print(f"  Runs:           {args.runs}")
    print("═" * 60)
    print()

    # Build configs
    configs = [
        BenchmarkConfig(kind="raw", model=args.model),
        BenchmarkConfig(kind="mesh", model=args.model, profile=args.accuracy),
    ]
    if args.reference and args.reference != args.model:
        configs.append(BenchmarkConfig(kind="raw", model=args.reference))

    # Load tasks
    tasks = []
    for tid in args.tasks:
        try:
            tasks.append(get_task(tid))
        except Exception as exc:
            print(f"  ⚠️  Skipping unknown task '{tid}': {exc}")

    if not tasks:
        print("❌ No valid tasks found. Exiting.")
        sys.exit(1)

    # Run benchmarks
    runner = BenchmarkRunner(
        small_model=args.model,
        large_model=args.reference or args.model,
        judge_model=None,
        audit_dir="benchmarks/.audit",
    )

    start = time.time()
    report = await runner.run(
        tasks=tasks,
        configs=configs,
        runs=args.runs,
        progress=True,
    )
    elapsed = time.time() - start

    # Render report
    print()
    print(render_report(report))

    # Boost comparison
    print()
    print("🚀 BOOST REPORT")
    print("═" * 60)
    print(f"{'':4s}{'Config':<45s} {'Quality':>8s} {'Cost':>10s} {'Tokens':>8s}")
    print("-" * 60)

    raw_quality = 0.0
    mesh_quality = 0.0
    raw_cost = 0.0
    mesh_cost = 0.0

    for summary in report.config_summaries:
        marker = "📊" if "raw" in summary.config_spec else "🚀"
        print(
            f"  {marker} {summary.config_spec:<43s} "
            f"{summary.quality_mean:>7.3f} "
            f"${summary.cost_mean:>9.6f} "
            f"{summary.tokens_mean:>7.0f}"
        )
        if "raw" in summary.config_spec and args.model in summary.config_spec:
            raw_quality = summary.quality_mean
            raw_cost = summary.cost_mean
        elif "mesh" in summary.config_spec:
            mesh_quality = summary.quality_mean
            mesh_cost = summary.cost_mean

    print("═" * 60)

    # Verdict
    if mesh_quality > raw_quality:
        improvement = ((mesh_quality - raw_quality) / max(raw_quality, 0.001)) * 100
        print(f"\n  ✅ Boost IMPROVED quality by {improvement:.1f}%")
        print(f"     Raw:     {raw_quality:.3f} → Boosted: {mesh_quality:.3f}")
    elif mesh_quality == raw_quality:
        print(f"\n  ➡️  Boost MATCHED raw quality ({mesh_quality:.3f})")
    else:
        degradation = ((raw_quality - mesh_quality) / max(raw_quality, 0.001)) * 100
        print(f"\n  ⚠️  Boost DEGRADED quality by {degradation:.1f}%")
        print(f"     Raw:     {raw_quality:.3f} → Boosted: {mesh_quality:.3f}")

    if raw_cost > 0 and mesh_cost > 0:
        cost_ratio = mesh_cost / raw_cost
        print(f"  💰 Cost ratio: {cost_ratio:.1f}x ({mesh_cost:.6f} vs {raw_cost:.6f})")

    # Compare with reference model if available
    if args.reference:
        ref_summaries = [
            s for s in report.config_summaries
            if args.reference in s.config_spec and "raw" in s.config_spec
        ]
        if ref_summaries:
            ref = ref_summaries[0]
            if mesh_quality >= ref.quality_mean:
                savings = (1 - mesh_cost / max(ref.cost_mean, 0.000001)) * 100
                print(f"\n  🏆 Boosted model BEATS reference ({ref.config_spec})")
                print(f"     Boosted: {mesh_quality:.3f} vs Reference: {ref.quality_mean:.3f}")
                print(f"     Cost savings: {savings:.0f}%")
            else:
                gap = ref.quality_mean - mesh_quality
                print(f"\n  📈 Gap to reference ({ref.config_spec}): {gap:.3f}")

    print(f"\n  ⏱️  Total benchmark time: {elapsed:.1f}s")

    # Save report
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(report.to_dict(), f, indent=2, default=str)
        print(f"  📄 Report saved to {out_path}")

    print()


if __name__ == "__main__":
    asyncio.run(main())
