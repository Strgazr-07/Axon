"""Benchmark entrypoint: incremental accuracy by verification profile layers."""

from __future__ import annotations

import sys

from axon.benchmark.__main__ import main as benchmark_main


def main() -> int:
    # Focused profile ladder for layer contribution analysis.
    argv = [
        "run",
        "--suite",
        "full",
        "--runs",
        "5",
        "--config",
        "raw/groq/llama-3.3-70b-versatile",
        "--config",
        "mesh/groq/llama-3.3-70b-versatile/FAST",
        "--config",
        "mesh/groq/llama-3.3-70b-versatile/STANDARD",
        "--config",
        "mesh/groq/llama-3.3-70b-versatile/HIGH",
        "--config",
        "mesh/groq/llama-3.3-70b-versatile/MAXIMUM",
    ]
    argv.extend(sys.argv[1:])
    return benchmark_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
