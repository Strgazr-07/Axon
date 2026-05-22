"""Validation planning for workspace agent runs."""

from __future__ import annotations

import importlib.util
import shlex
from pathlib import Path

from axon.workspace.models import ImpactReport, ValidationCheck, ValidationPlan
from axon.workspace.repository import RepoMap


class ValidationPlanner:
    """Derive validation checks from repo metadata, file types, and impact."""

    def build(
        self,
        *,
        changed_files: list[str],
        impact: ImpactReport,
        repo_map: RepoMap,
        requested_commands: list[str] | None = None,
    ) -> ValidationPlan:
        checks: list[ValidationCheck] = []
        changed_python = [path for path in changed_files if path.endswith(".py")]
        changed_js = [path for path in changed_files if path.endswith((".js", ".jsx", ".ts", ".tsx"))]
        manifests = set(repo_map.manifests)

        if changed_python:
            quoted = " ".join(shlex.quote(path) for path in changed_python)
            checks.append(ValidationCheck(name="python-compile", command=f"python -m py_compile {quoted}"))
            if impact.related_tests and importlib.util.find_spec("pytest") is not None:
                quoted_tests = " ".join(shlex.quote(path) for path in impact.related_tests[:8])
                checks.append(ValidationCheck(name="pytest-targeted", command=f"python -m pytest {quoted_tests}"))
            if importlib.util.find_spec("ruff") is not None and "pyproject.toml" in manifests:
                checks.append(ValidationCheck(name="ruff-check", command="python -m ruff check ."))
            if importlib.util.find_spec("mypy") is not None and "pyproject.toml" in manifests:
                checks.append(ValidationCheck(name="mypy-check", command="python -m mypy ."))

        if changed_js:
            package_manager = _detect_package_manager(manifests)
            if package_manager:
                checks.append(ValidationCheck(name="js-test", command=f"{package_manager} test"))
                checks.append(ValidationCheck(name="js-lint", command=f"{package_manager} run lint"))
                checks.append(ValidationCheck(name="js-typecheck", command=f"{package_manager} run typecheck"))

        for raw in requested_commands or []:
            command = str(raw).strip()
            if command:
                checks.append(ValidationCheck(name=command, command=command))

        return ValidationPlan(checks=_dedupe_checks(checks))


def _detect_package_manager(manifests: set[str]) -> str:
    if "pnpm-lock.yaml" in manifests:
        return "pnpm"
    if "yarn.lock" in manifests:
        return "yarn"
    if "package.json" in manifests:
        return "npm"
    return ""


def _dedupe_checks(checks: list[ValidationCheck]) -> list[ValidationCheck]:
    seen: set[str] = set()
    result: list[ValidationCheck] = []
    for check in checks:
        if check.command in seen:
            continue
        seen.add(check.command)
        result.append(check)
    return result
