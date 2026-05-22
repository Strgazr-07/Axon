"""Benchmark task suite definitions for axon."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from axon.protocol.brief import OutputType


class GradingMode(str, Enum):
    CODE_TESTS = "code_tests"
    RUBRIC = "rubric"


@dataclass(frozen=True)
class CodeTestCase:
    """Single code test for a generated solution."""

    id: str
    kind: Literal["expression", "snippet"] = "expression"
    expression: str = ""
    expected: Any = None
    snippet: str = ""


@dataclass(frozen=True)
class BenchmarkTask:
    """Task definition with objective grading metadata."""

    id: str
    prompt: str
    output_type: OutputType
    grading_mode: GradingMode
    code_tests: list[CodeTestCase] = field(default_factory=list)
    rubric: dict[str, int] = field(default_factory=dict)

    @property
    def max_score(self) -> int:
        if self.grading_mode == GradingMode.CODE_TESTS:
            return len(self.code_tests)
        return sum(self.rubric.values())


def build_full_suite() -> list[BenchmarkTask]:
    """Build the complete default benchmark suite."""
    return [
        BenchmarkTask(
            id="code-001",
            output_type=OutputType.CODE,
            grading_mode=GradingMode.CODE_TESTS,
            prompt=(
                "Write Python code that defines a function named "
                "`pairs_summing_to(nums, target)`.\n"
                "Requirements:\n"
                "1) Input `nums` is a list of integers\n"
                "2) Return all unique value pairs that sum to `target`\n"
                "3) No duplicate pairs in output\n"
                "4) Return type can be list[tuple[int, int]] or set[tuple[int, int]]\n"
                "5) Order of pairs does not matter\n"
                "Output only valid Python code."
            ),
            code_tests=[
                CodeTestCase(
                    id="basic_pairs",
                    expression="set(pairs_summing_to([1,2,3,4], 5))",
                    expected={(1, 4), (2, 3)},
                ),
                CodeTestCase(
                    id="empty_input",
                    expression="set(pairs_summing_to([], 5))",
                    expected=set(),
                ),
                CodeTestCase(
                    id="dedupe",
                    expression="set(pairs_summing_to([2,2,2], 4))",
                    expected={(2, 2)},
                ),
                CodeTestCase(
                    id="single_item",
                    expression="set(pairs_summing_to([1], 2))",
                    expected=set(),
                ),
            ],
        ),
        BenchmarkTask(
            id="code-002",
            output_type=OutputType.CODE,
            grading_mode=GradingMode.CODE_TESTS,
            prompt=(
                "Write Python code defining a context manager named `timed_block` "
                "using `contextlib.contextmanager`.\n"
                "Signature: timed_block(label: str = 'block').\n"
                "Behavior: when used in a `with` block, it prints "
                "`<label>: <elapsed_ms>ms` to stdout when the block exits, "
                "including when exceptions occur.\n"
                "Output only valid Python code."
            ),
            code_tests=[
                CodeTestCase(
                    id="with_block_prints_ms",
                    kind="snippet",
                    snippet=(
                        "import contextlib\n"
                        "import io\n"
                        "import time\n"
                        "buf = io.StringIO()\n"
                        "with contextlib.redirect_stdout(buf):\n"
                        "    with timed_block('work'):\n"
                        "        time.sleep(0.01)\n"
                        "out = buf.getvalue().strip().lower()\n"
                        "passed = ('work:' in out) and ('ms' in out)\n"
                        "detail = out\n"
                    ),
                ),
                CodeTestCase(
                    id="exception_path_still_prints",
                    kind="snippet",
                    snippet=(
                        "import contextlib\n"
                        "import io\n"
                        "buf = io.StringIO()\n"
                        "try:\n"
                        "    with contextlib.redirect_stdout(buf):\n"
                        "        with timed_block('err'):\n"
                        "            raise ValueError('boom')\n"
                        "except ValueError:\n"
                        "    pass\n"
                        "out = buf.getvalue().strip().lower()\n"
                        "passed = ('err:' in out) and ('ms' in out)\n"
                        "detail = out\n"
                    ),
                ),
            ],
        ),
        BenchmarkTask(
            id="code-003",
            output_type=OutputType.CODE,
            grading_mode=GradingMode.CODE_TESTS,
            prompt=(
                "Write Python code implementing a thread-safe class "
                "`RateLimiter(max_calls: int, per_seconds: float = 1.0)`.\n"
                "It must expose method `allow() -> bool`.\n"
                "Behavior: allow at most `max_calls` calls in each rolling window "
                "of `per_seconds`; return True if allowed, False otherwise.\n"
                "Output only valid Python code."
            ),
            code_tests=[
                CodeTestCase(
                    id="limit_enforced",
                    kind="snippet",
                    snippet=(
                        "rl = RateLimiter(max_calls=3, per_seconds=1.0)\n"
                        "vals = [rl.allow() for _ in range(4)]\n"
                        "passed = vals == [True, True, True, False]\n"
                        "detail = vals\n"
                    ),
                ),
                CodeTestCase(
                    id="window_resets",
                    kind="snippet",
                    snippet=(
                        "import time\n"
                        "rl = RateLimiter(max_calls=2, per_seconds=0.2)\n"
                        "vals = [rl.allow(), rl.allow(), rl.allow()]\n"
                        "time.sleep(0.25)\n"
                        "after = rl.allow()\n"
                        "passed = vals == [True, True, False] and after is True\n"
                        "detail = {'before': vals, 'after': after}\n"
                    ),
                ),
                CodeTestCase(
                    id="thread_safety",
                    kind="snippet",
                    snippet=(
                        "import threading\n"
                        "rl = RateLimiter(max_calls=20, per_seconds=1.0)\n"
                        "counter = {'allowed': 0}\n"
                        "lock = threading.Lock()\n"
                        "def worker():\n"
                        "    if rl.allow():\n"
                        "        with lock:\n"
                        "            counter['allowed'] += 1\n"
                        "threads = [threading.Thread(target=worker) for _ in range(80)]\n"
                        "for t in threads:\n"
                        "    t.start()\n"
                        "for t in threads:\n"
                        "    t.join()\n"
                        "passed = counter['allowed'] <= 20\n"
                        "detail = counter['allowed']\n"
                    ),
                ),
            ],
        ),
        BenchmarkTask(
            id="analysis-001",
            output_type=OutputType.RESEARCH,
            grading_mode=GradingMode.RUBRIC,
            prompt=(
                "Compare 3 palindrome-validation strategies for production systems "
                "and justify one recommendation."
            ),
            rubric={
                "covers_3_strategies": 2,
                "each_has_tradeoffs": 2,
                "recommendation_justified": 3,
                "production_concerns_raised": 2,
                "no_factual_errors": 1,
            },
        ),
        BenchmarkTask(
            id="analysis-002",
            output_type=OutputType.RESEARCH,
            grading_mode=GradingMode.RUBRIC,
            prompt=(
                "Explain tradeoffs between SQL and NoSQL for a high-write IoT "
                "application. Give a specific recommendation."
            ),
            rubric={
                "covers_write_throughput": 2,
                "covers_schema_flexibility": 2,
                "covers_consistency_tradeoff": 2,
                "specific_recommendation": 2,
                "justified_for_iot_context": 2,
            },
        ),
    ]


def get_task(task_id: str) -> BenchmarkTask:
    """Lookup a task by id."""
    for task in build_full_suite():
        if task.id == task_id:
            return task
    raise ValueError(f"Unknown benchmark task: {task_id}")


def get_suite(name: str) -> list[BenchmarkTask]:
    """Return a named suite slice."""
    tasks = build_full_suite()
    normalized = name.strip().lower()
    if normalized == "full":
        return tasks
    if normalized == "code":
        return [task for task in tasks if task.id.startswith("code-")]
    if normalized == "analysis":
        return [task for task in tasks if task.id.startswith("analysis-")]
    if normalized == "quick":
        return [task for task in tasks if task.id in {"code-001", "analysis-001"}]
    raise ValueError(f"Unknown suite '{name}'. Expected: full, code, analysis, quick.")
