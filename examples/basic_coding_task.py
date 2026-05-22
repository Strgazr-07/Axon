"""Basic coding task example — v0.5 single-model architecture."""

from __future__ import annotations

import argparse
import asyncio
import logging

from axon.mesh import axon


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

# Model presets for convenience
MODEL_PRESETS = {
    "free": "groq/llama-3.3-70b-versatile",
    "anthropic": "claude-sonnet-4-6",
    "openai": "gpt-4o",
    "local": "ollama/llama3.1:70b",
    "gemini": "gemini/gemini-2.5-flash",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a basic axon coding task.")
    parser.add_argument(
        "--accuracy",
        default="fast",
        choices=["fast", "standard", "high", "maximum"],
        help="Accuracy profile to run.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (any LiteLLM-compatible string). Overrides --preset.",
    )
    parser.add_argument(
        "--preset",
        default="free",
        choices=list(MODEL_PRESETS.keys()),
        help="Model preset (convenience shortcut).",
    )
    parser.add_argument(
        "--task",
        default=(
            "Write a Python function that checks if a string is a valid palindrome, "
            "ignoring spaces and punctuation"
        ),
        help="Task to execute.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    # Resolve model name: --model overrides --preset
    model = args.model or MODEL_PRESETS.get(args.preset, "groq/llama-3.3-70b-versatile")

    mesh = axon(model=model, accuracy=args.accuracy)

    print("=" * 65)
    print("  axon v0.5 Runtime")
    print("=" * 65)
    print(f"  Model:    {model}")
    print(f"  Profile:  {args.accuracy.upper()}")
    print("=" * 65)

    print(f"\n  Task: {args.task}")
    print("\n  Executing...\n")

    result = await mesh.run(args.task)

    print(f"\n{'=' * 65}")
    print(f"  Status: {result.status.value}")
    print(f"{'=' * 65}")
    print(f"\n{result.output}")
    print("\n--- Metrics ---")
    print(f"  Tokens:       {result.total_tokens} total")
    if result.agent_results:
        total_in = sum(r.input_tokens for r in result.agent_results)
        total_out = sum(r.output_tokens for r in result.agent_results)
        print(f"                {total_in} input + {total_out} output")
    print(f"  Cost:         Est. ${result.total_cost_usd:.6f}")
    print(f"  Wall time:    {result.wall_time_ms:.0f}ms")
    print(f"  Batches:      {result.batches_executed}")
    print(f"  Agents used:  {result.agents_used}")
    if result.agent_results:
        print("\n--- Accuracy Layers ---")
        for agent_result in result.agent_results:
            layers = ", ".join(agent_result.accuracy_layers_triggered) or "none"
            print(
                f"  {agent_result.sub_task_id} "
                f"({agent_result.agent_type.value}): {layers}"
            )

    if result.errors:
        print(f"\n  Errors: {result.errors}")

    if result.escalated:
        print(f"\n  Escalated: {result.escalation_reason}")


if __name__ == "__main__":
    asyncio.run(main())
