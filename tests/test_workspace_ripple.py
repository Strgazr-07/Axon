from __future__ import annotations

import asyncio
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path

from axon.llm.client import CompletionResult
from axon.workspace.config import ConfigManager
from axon.workspace.models import (
    ExecutionMode,
    ProviderProfile,
    SessionMode,
    WorkspaceSessionConfig,
)
from axon.workspace.persistence import SessionStore
from axon.workspace.session import AxonSession


@dataclass
class _FakeModel:
    responses: list[str]
    seen_prompts: list[str] = field(default_factory=list)
    model: str = "fake/test-model"

    async def call(
        self,
        prompt: str,
        *,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> CompletionResult:
        self.seen_prompts.append(prompt)
        if not self.responses:
            raise AssertionError(f"No fake response left for: {prompt[:120]}")
        return CompletionResult(
            content=self.responses.pop(0),
            model=self.model,
            input_tokens=10,
            output_tokens=20,
            total_tokens=30,
            cost_usd=0.0,
        )


def _build_chain_repo(root: Path) -> None:
    """a.py imports b.py imports c.py; tests/test_c.py covers c.py."""
    (root / "c.py").write_text(
        "def core_value() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    (root / "b.py").write_text(
        "from c import core_value\n\n"
        "def via_b() -> int:\n    return core_value() + 1\n",
        encoding="utf-8",
    )
    (root / "a.py").write_text(
        "from b import via_b\n\n"
        "def via_a() -> int:\n    return via_b() + 1\n",
        encoding="utf-8",
    )
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_c.py").write_text(
        "from c import core_value\n\n"
        "def test_core_value():\n    assert core_value() == 1\n",
        encoding="utf-8",
    )


class WorkspaceRippleTests(unittest.TestCase):
    def test_transitive_ripple_to_depth_2_with_symbol_callers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as state_tmp:
            root = Path(tmp)
            _build_chain_repo(root)
            config = WorkspaceSessionConfig(
                workspace_path=str(root),
                provider=ProviderProfile.OLLAMA,
                model="llama3.1:8b",
                mode=SessionMode.AGENT,
                execution_mode=ExecutionMode.SANDBOX_COPY,
                max_ripple_depth=2,
                max_ripple_files=25,
                max_retries=0,
            )
            store = SessionStore(Path(state_tmp))
            fake = _FakeModel(
                responses=[
                    # planner
                    """{"summary": "Rename core_value", "steps": ["edit c.py"],
                       "files_to_inspect": ["c.py"], "files_to_modify": ["c.py"],
                       "commands_to_run": [], "acceptance_criteria": ["renamed"]}""",
                    # editor
                    """{"summary": "Rename core_value to core_value_v2",
                        "changes": [
                          {"path": "c.py", "action": "write",
                           "content": "def core_value() -> int:\\n    return 2\\n"}
                        ]}""",
                ]
            )
            session = AxonSession(
                config,
                config_manager=ConfigManager(path=str(root / "config.json")),
                model_client=fake,
                session_store=store,
            )
            try:
                summary = asyncio.run(session.agent("Bump c.py return value to 2."))
                impact = summary.impact_report
                # Depth-2 ripple: b.py imports c, a.py imports b.
                self.assertIn("b.py", impact.related_files)
                self.assertIn("a.py", impact.related_files)
                self.assertGreaterEqual(impact.ripple_depth, 2)
                # Test mapping should pull in tests/test_c.py.
                self.assertIn("tests/test_c.py", impact.related_tests)
                # Symbol-level callers: b.py references core_value.
                self.assertIn("b.py", impact.ripple_callers)
                self.assertIn("core_value", impact.ripple_callers["b.py"])
            finally:
                session.close()

    def test_ripple_respects_file_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as state_tmp:
            root = Path(tmp)
            _build_chain_repo(root)
            config = WorkspaceSessionConfig(
                workspace_path=str(root),
                provider=ProviderProfile.OLLAMA,
                model="llama3.1:8b",
                mode=SessionMode.AGENT,
                execution_mode=ExecutionMode.SANDBOX_COPY,
                max_ripple_depth=5,
                max_ripple_files=1,  # hard cap
                max_retries=0,
            )
            store = SessionStore(Path(state_tmp))
            fake = _FakeModel(
                responses=[
                    """{"summary": "x", "steps": [], "files_to_inspect": ["c.py"],
                       "files_to_modify": ["c.py"], "commands_to_run": [],
                       "acceptance_criteria": []}""",
                    """{"summary": "x", "changes": [
                       {"path": "c.py", "action": "write",
                        "content": "def core_value() -> int:\\n    return 3\\n"}]}""",
                ]
            )
            session = AxonSession(
                config,
                config_manager=ConfigManager(path=str(root / "config.json")),
                model_client=fake,
                session_store=store,
            )
            try:
                summary = asyncio.run(session.agent("touch c.py"))
                self.assertLessEqual(len(summary.impact_report.related_files), 1)
            finally:
                session.close()


if __name__ == "__main__":
    unittest.main()
