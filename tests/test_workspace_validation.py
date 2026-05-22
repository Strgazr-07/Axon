from __future__ import annotations

import unittest
from unittest.mock import patch

from axon.workspace.models import ImpactReport
from axon.workspace.repository import RepoFile, RepoMap
from axon.workspace.validation import ValidationPlanner


class WorkspaceValidationTests(unittest.TestCase):
    def test_validation_planner_adds_python_checks_and_requested_commands(self) -> None:
        planner = ValidationPlanner()
        repo_map = RepoMap(
            workspace_path="C:/repo",
            files=[RepoFile(path="app.py", language="python", size=20)],
            manifests=["pyproject.toml"],
        )
        impact = ImpactReport(changed_files=["app.py"], related_tests=["tests/test_app.py"])

        with patch("importlib.util.find_spec", side_effect=lambda name: object() if name in {"pytest", "ruff", "mypy"} else None):
            plan = planner.build(
                changed_files=["app.py"],
                impact=impact,
                repo_map=repo_map,
                requested_commands=["python -m pytest tests/test_app.py"],
            )

        commands = [item.command for item in plan.checks]
        self.assertIn("python -m py_compile app.py", commands)
        self.assertIn("python -m pytest tests/test_app.py", commands)
        self.assertIn("python -m ruff check .", commands)
        self.assertIn("python -m mypy .", commands)


if __name__ == "__main__":
    unittest.main()
