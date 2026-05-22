"""Benchmark entrypoint: axon profiles vs single-call baselines."""

from __future__ import annotations

import sys

from axon.benchmark.__main__ import main as benchmark_main


def main() -> int:
    # Default behavior mirrors the architecture doc: full suite, 5 runs.
    argv = ["run", "--suite", "full", "--runs", "5"]
    argv.extend(sys.argv[1:])
    return benchmark_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
