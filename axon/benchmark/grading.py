"""Benchmark grading utilities for code and rubric-based tasks."""

from __future__ import annotations

import asyncio
import json
import re
import traceback
from dataclasses import dataclass, field
from typing import Any

from axon.benchmark.suite import BenchmarkTask, CodeTestCase, GradingMode
from axon.llm.router import ModelClient


@dataclass
class CodeTestResult:
    """Result of one code test case."""

    id: str
    passed: bool
    error: str = ""
    actual_repr: str = ""
    expected_repr: str = ""


@dataclass
class CodeGrade:
    """Aggregated grading result for code output."""

    score: float
    passed_tests: int
    total_tests: int
    syntax_valid: bool
    extracted_code: str
    test_results: list[CodeTestResult] = field(default_factory=list)


@dataclass
class RubricGrade:
    """Aggregated grading result for rubric output."""

    total: int
    max_possible: int
    normalized: float
    breakdown: dict[str, dict[str, Any]]
    used_model_judge: bool
    raw_judge_response: str = ""


class BenchmarkGrader:
    """Task-aware grading for benchmark outputs."""

    def __init__(
        self,
        judge_model: ModelClient | None = None,
        test_timeout_seconds: float = 4.0,
    ) -> None:
        self.judge_model = judge_model
        self.test_timeout_seconds = test_timeout_seconds

    async def grade_code(self, task: BenchmarkTask, output: str) -> CodeGrade:
        """Grade a code task by executing objective tests."""
        if task.grading_mode != GradingMode.CODE_TESTS:
            raise ValueError(f"Task {task.id} is not a code-tests task.")

        code = _extract_python_code(output)
        syntax_valid = True
        syntax_error = ""
        try:
            compile(code, "<candidate>", "exec")
        except Exception as exc:
            syntax_valid = False
            syntax_error = str(exc)

        results: list[CodeTestResult] = []
        if syntax_valid:
            for test in task.code_tests:
                results.append(await self._run_code_test(code, test))
        else:
            for test in task.code_tests:
                results.append(
                    CodeTestResult(
                        id=test.id,
                        passed=False,
                        error=f"Syntax error: {syntax_error}",
                    )
                )

        passed_tests = sum(1 for item in results if item.passed)
        total_tests = len(results)
        score = (passed_tests / total_tests) if total_tests else 0.0
        return CodeGrade(
            score=score,
            passed_tests=passed_tests,
            total_tests=total_tests,
            syntax_valid=syntax_valid,
            extracted_code=code,
            test_results=results,
        )

    async def grade_rubric(self, task: BenchmarkTask, output: str) -> RubricGrade:
        """Grade analysis output with model-as-judge, fallback to heuristic."""
        if task.grading_mode != GradingMode.RUBRIC:
            raise ValueError(f"Task {task.id} is not a rubric task.")

        if self.judge_model is not None:
            try:
                return await self._grade_rubric_with_model(task, output)
            except Exception:
                # Fall back to deterministic heuristic if judge call fails.
                pass

        return self._grade_rubric_heuristic(task, output)

    async def _run_code_test(self, code: str, test: CodeTestCase) -> CodeTestResult:
        def _execute() -> dict[str, Any]:
            namespace: dict[str, Any] = {}
            try:
                exec(code, namespace)
                if test.kind == "expression":
                    actual = eval(test.expression, namespace)
                    expected = test.expected
                    return {
                        "passed": actual == expected,
                        "actual_repr": repr(actual),
                        "expected_repr": repr(expected),
                        "error": "",
                    }

                exec(test.snippet, namespace)
                passed = bool(namespace.get("passed", False))
                detail = namespace.get("detail", "")
                return {
                    "passed": passed,
                    "actual_repr": repr(detail),
                    "expected_repr": "passed=True",
                    "error": "",
                }
            except Exception:
                return {
                    "passed": False,
                    "actual_repr": "",
                    "expected_repr": "",
                    "error": traceback.format_exc()[-1200:],
                }

        try:
            data = await asyncio.wait_for(
                asyncio.to_thread(_execute),
                timeout=self.test_timeout_seconds,
            )
        except asyncio.TimeoutError:
            return CodeTestResult(id=test.id, passed=False, error="Test timed out.")

        return CodeTestResult(
            id=test.id,
            passed=bool(data.get("passed", False)),
            error=str(data.get("error", "")),
            actual_repr=str(data.get("actual_repr", "")),
            expected_repr=str(data.get("expected_repr", "")),
        )

    async def _grade_rubric_with_model(self, task: BenchmarkTask, output: str) -> RubricGrade:
        rubric_json = json.dumps(task.rubric, indent=2)
        prompt = (
            "Score the candidate response against each rubric criterion.\n"
            "Return JSON only with this shape:\n"
            "{\n"
            '  "scores": {\n'
            '    "<criterion>": {"score": <int>, "reason": "<short reason>"}\n'
            "  }\n"
            "}\n\n"
            "Rules:\n"
            "- Score must be integer in [0, max].\n"
            "- Use the rubric max for each criterion.\n"
            "- Be strict and evidence-based.\n\n"
            f"Rubric:\n{rubric_json}\n\n"
            f"Candidate response:\n{output}"
        )

        result = await self.judge_model.call(
            prompt=prompt,
            system="You are a strict evaluator. Return JSON only.",
            temperature=0.0,
            max_tokens=1200,
        )
        parsed = _parse_json_like(result.content)
        scores = parsed.get("scores", parsed if isinstance(parsed, dict) else {})

        breakdown: dict[str, dict[str, Any]] = {}
        total = 0
        max_possible = sum(task.rubric.values())

        for criterion, max_score in task.rubric.items():
            item = scores.get(criterion, 0)
            if isinstance(item, dict):
                raw_score = item.get("score", 0)
                reason = str(item.get("reason", ""))
            else:
                raw_score = item
                reason = ""
            try:
                score = int(raw_score)
            except Exception:
                score = 0
            score = max(0, min(max_score, score))
            total += score
            breakdown[criterion] = {
                "score": score,
                "max": max_score,
                "reason": reason,
            }

        return RubricGrade(
            total=total,
            max_possible=max_possible,
            normalized=(total / max_possible if max_possible else 0.0),
            breakdown=breakdown,
            used_model_judge=True,
            raw_judge_response=result.content,
        )

    def _grade_rubric_heuristic(self, task: BenchmarkTask, output: str) -> RubricGrade:
        text = output.lower()
        stop_words = {
            "covers",
            "each",
            "for",
            "the",
            "and",
            "is",
            "no",
            "specific",
            "has",
        }
        breakdown: dict[str, dict[str, Any]] = {}
        total = 0

        for criterion, max_score in task.rubric.items():
            if criterion == "no_factual_errors":
                score = max_score
                reason = "Heuristic fallback cannot verify facts; assumed non-factual errors absent."
            else:
                words = [
                    part
                    for part in criterion.split("_")
                    if part and part not in stop_words
                ]
                if not words:
                    score = 0
                    reason = "No evaluable tokens in criterion."
                else:
                    hits = sum(1 for word in words if word in text)
                    ratio = hits / len(words)
                    score = int(round(max_score * ratio))
                    reason = f"Heuristic keyword hits: {hits}/{len(words)}."

            score = max(0, min(max_score, score))
            total += score
            breakdown[criterion] = {"score": score, "max": max_score, "reason": reason}

        max_possible = sum(task.rubric.values())
        return RubricGrade(
            total=total,
            max_possible=max_possible,
            normalized=(total / max_possible if max_possible else 0.0),
            breakdown=breakdown,
            used_model_judge=False,
            raw_judge_response="",
        )


def _extract_python_code(output: str) -> str:
    """Extract Python code from markdown/code-fenced output."""
    if not output.strip():
        return output

    py_fence = re.search(r"```python\s*(.*?)```", output, flags=re.IGNORECASE | re.DOTALL)
    if py_fence:
        return py_fence.group(1).strip()

    any_fence = re.search(r"```(?:\w+)?\s*(.*?)```", output, flags=re.DOTALL)
    if any_fence:
        return any_fence.group(1).strip()

    # If model returned XML CoT tags, keep execute section when present.
    execute_match = re.search(r"<execute>(.*?)</execute>", output, flags=re.DOTALL)
    if execute_match:
        return execute_match.group(1).strip()

    return output.strip()


def _parse_json_like(text: str) -> dict[str, Any]:
    raw = text.strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        try:
            parsed = json.loads(fence.group(1).strip())
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass

    # Last resort: attempt to find first JSON object.
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}
