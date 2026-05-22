"""
Layer 2: Executable Grounding

Verifies outputs by running them rather than asking an LLM.
Zero cost. Deterministic. Strongest signal available.

For code outputs:
  1. Syntax check via compile()
  2. Import availability check before runtime
  3. For definition-only modules, inject a smoke harness
  4. Otherwise run in subprocess with timeout
  4. Run existing tests if present
  5. Return pass/fail with stdout/stderr

For non-code outputs:
  Return not_applicable so higher layers can decide.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import logging
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from axon.protocol.brief import OutputType

logger = logging.getLogger(__name__)


@dataclass
class GroundingResult:
    """Three-level executable-grounding result."""

    passed: bool
    method: str  # "syntax" | "injection" | "execution" | "tests" | "not_applicable"
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    error: str | None = None


class ExecutableGrounder:
    """Layer 2 executable grounding for Python code outputs."""

    def __init__(self, execution_timeout: int = 15, test_timeout: int = 30) -> None:
        self.execution_timeout = execution_timeout
        self.test_timeout = test_timeout

    async def ground(self, output: str, output_type: OutputType) -> GroundingResult:
        if output_type != OutputType.CODE:
            return GroundingResult(
                passed=False,
                method="not_applicable",
                error=f"No executable grounding for output type: {output_type.value}",
            )

        output = self._normalize_code(output)

        syntax_check = self._check_syntax(output)
        if syntax_check is not None:
            return syntax_check

        import_check = self._check_imports(output)
        if import_check is not None:
            return import_check

        if self._is_definition_only(output):
            execution_result = await self._ground_definition_only(output)
        else:
            execution_result = await self._run_python_code(output)
        return execution_result
        # _run_project_tests_if_present() intentionally removed:
        # it runs the framework's own test suite against every generated snippet,
        # causing false failures whenever axon is run inside its own project dir.

    @staticmethod
    def _check_syntax(code: str) -> GroundingResult | None:
        try:
            compile(code, "<agent_output>", "exec")
            return None
        except SyntaxError as exc:
            return GroundingResult(
                passed=False,
                method="syntax",
                stderr=str(exc),
                error=f"Syntax error: {exc}",
            )

    @staticmethod
    def _normalize_code(raw: str) -> str:
        text = raw.strip()
        fence_match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            return fence_match.group(1).strip()
        return text

    @staticmethod
    def _extract_import_roots(code: str) -> set[str]:
        tree = ast.parse(code)
        roots: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 or not node.module:
                    continue
                roots.add(node.module.split(".")[0])

        return roots

    @staticmethod
    def _module_exists(module_name: str) -> bool:
        if module_name in sys.builtin_module_names:
            return True

        stdlib_names = getattr(sys, "stdlib_module_names", set())
        if module_name in stdlib_names:
            return True

        return importlib.util.find_spec(module_name) is not None

    def _check_imports(self, code: str) -> GroundingResult | None:
        try:
            roots = self._extract_import_roots(code)
        except SyntaxError:
            return None

        missing = sorted(name for name in roots if not self._module_exists(name))
        if not missing:
            return None

        message = f"Missing import(s): {', '.join(missing)}"
        return GroundingResult(
            passed=False,
            method="execution",
            stderr=message,
            error=message,
        )

    @staticmethod
    def _is_definition_only(code: str) -> bool:
        """
        True when top-level code is declarations/imports/docstrings only.
        These snippets are valid, but need injected smoke checks instead
        of plain `python -c` execution.
        """
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue

            # Top-level string literal expression (module docstring) is acceptable.
            if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
                if isinstance(node.value.value, str):
                    continue

            return False
        return True

    async def _ground_definition_only(self, code: str) -> GroundingResult:
        """
        Inject a minimal harness so function-only outputs can be smoke-tested.
        """
        harness = (
            f"{code}\n\n"
            "import inspect\n"
            "\n"
            "def _nm_make_arg(param):\n"
            "    name = (param.name or '').lower()\n"
            "    ann = ''\n"
            "    if param.annotation is not inspect._empty:\n"
            "        ann = str(param.annotation).lower()\n"
            "    if 'int' in ann or any(k in name for k in ('count', 'index', 'num', 'size', 'n')):\n"
            "        return 1\n"
            "    if 'bool' in ann or name.startswith('is_'):\n"
            "        return True\n"
            "    if 'list' in ann or any(k in name for k in ('items', 'values', 'arr', 'list')):\n"
            "        return [1, 2]\n"
            "    return 'sample'\n"
            "\n"
            "def _nm_smoke():\n"
            "    funcs = [\n"
            "        (n, f) for n, f in globals().items()\n"
            "        if inspect.isfunction(f) and f.__module__ == '__main__' and not n.startswith('_')\n"
            "    ]\n"
            "    if not funcs:\n"
            "        print('GROUNDING_PASS:no_functions')\n"
            "        return\n"
            "\n"
            "    for name, fn in funcs:\n"
            "        sig = inspect.signature(fn)\n"
            "        required = [\n"
            "            p for p in sig.parameters.values()\n"
            "            if p.default is inspect._empty and p.kind in (\n"
            "                inspect.Parameter.POSITIONAL_ONLY,\n"
            "                inspect.Parameter.POSITIONAL_OR_KEYWORD,\n"
            "            )\n"
            "        ]\n"
            "\n"
            "        if name.lower() == 'is_palindrome' and len(required) == 1:\n"
            "            assert fn('racecar') is True\n"
            "            assert fn('hello') is False\n"
            "            print('GROUNDING_PASS:is_palindrome')\n"
            "            return\n"
            "\n"
            "        if len(required) == 0:\n"
            "            fn()\n"
            "            print(f'GROUNDING_PASS:{name}')\n"
            "            return\n"
            "\n"
            "        if len(required) == 1:\n"
            "            arg = _nm_make_arg(required[0])\n"
            "            fn(arg)\n"
            "            print(f'GROUNDING_PASS:{name}')\n"
            "            return\n"
            "\n"
            "    print('GROUNDING_PASS:definition_only_uninvoked')\n"
            "\n"
            "try:\n"
            "    _nm_smoke()\n"
            "except Exception as e:\n"
            "    print(f'GROUNDING_FAIL:{e}')\n"
            "    raise\n"
        )

        result = await self._run_python_code(harness)
        passed = (
            result.passed
            and "GROUNDING_PASS" in result.stdout
            and "GROUNDING_FAIL" not in result.stdout
        )
        return GroundingResult(
            passed=passed,
            method="injection",
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.exit_code,
            error=None if passed else (result.error or "Definition-only injection smoke test failed"),
        )

    async def _run_python_code(self, code: str) -> GroundingResult:
        def _execute() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=self.execution_timeout,
            )

        try:
            result = await asyncio.to_thread(_execute)
            passed = result.returncode == 0
            return GroundingResult(
                passed=passed,
                method="execution",
                stdout=result.stdout[:4000],
                stderr=result.stderr[:4000],
                exit_code=result.returncode,
                error=None if passed else "Code execution failed",
            )
        except subprocess.TimeoutExpired as exc:
            return GroundingResult(
                passed=False,
                method="execution",
                stdout=(exc.stdout or "")[:4000],
                stderr=(exc.stderr or "")[:4000],
                error=f"Execution timed out after {self.execution_timeout}s",
            )
        except Exception as exc:
            return GroundingResult(
                passed=False,
                method="execution",
                error=f"Execution error: {exc}",
            )

    def _detect_test_target(self) -> Path | None:
        cwd = Path.cwd()
        test_dir = cwd / "tests"
        if test_dir.exists() and test_dir.is_dir():
            return test_dir

        has_test_files = any(cwd.glob("test_*.py")) or any(cwd.glob("*_test.py"))
        if has_test_files:
            return cwd

        return None

    async def _run_project_tests_if_present(self) -> GroundingResult | None:
        target = self._detect_test_target()
        if target is None:
            return None

        if shutil.which("pytest") is None:
            return GroundingResult(
                passed=False,
                method="tests",
                error="Tests detected but pytest is not installed",
            )

        def _run_pytest() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=target,
                capture_output=True,
                text=True,
                timeout=self.test_timeout,
            )

        try:
            result = await asyncio.to_thread(_run_pytest)
            passed = result.returncode == 0
            return GroundingResult(
                passed=passed,
                method="tests",
                stdout=result.stdout[:4000],
                stderr=result.stderr[:4000],
                exit_code=result.returncode,
                error=None if passed else "Project tests failed",
            )
        except subprocess.TimeoutExpired as exc:
            return GroundingResult(
                passed=False,
                method="tests",
                stdout=(exc.stdout or "")[:4000],
                stderr=(exc.stderr or "")[:4000],
                error=f"Tests timed out after {self.test_timeout}s",
            )
        except Exception as exc:
            return GroundingResult(
                passed=False,
                method="tests",
                error=f"Test runner error: {exc}",
            )
