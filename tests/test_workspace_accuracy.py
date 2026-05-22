from __future__ import annotations

import asyncio
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

from axon.llm.client import CompletionResult
from axon.workspace.config import ConfigManager
from axon.workspace.models import (
    AccuracyLevel,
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
            raise AssertionError(f"No fake response left: {prompt[:120]}")
        return CompletionResult(
            content=self.responses.pop(0),
            model=self.model,
            input_tokens=10,
            output_tokens=20,
            total_tokens=30,
            cost_usd=0.0,
        )


_PLAN_RESPONSE = """
{"summary": "Update greet", "steps": [], "files_to_inspect": ["app.py"],
 "files_to_modify": ["app.py"], "commands_to_run": [], "acceptance_criteria": []}
"""

_EDIT_RESPONSE = """
{"summary": "Rewrite app.py", "changes": [
  {"path": "app.py", "action": "write",
   "content": "def greet(name: str) -> str:\\n    return f'hi {name}'\\n"}
]}
"""


def _make_session(level: AccuracyLevel, root: Path, state_dir: Path):
    config = WorkspaceSessionConfig(
        workspace_path=str(root),
        provider=ProviderProfile.OLLAMA,
        model="llama3.1:8b",
        mode=SessionMode.AGENT,
        execution_mode=ExecutionMode.SANDBOX_COPY,
        accuracy_level=level,
        max_retries=0,
    )
    store = SessionStore(state_dir)
    fake = _FakeModel(responses=[_PLAN_RESPONSE, _EDIT_RESPONSE])
    return (
        AxonSession(
            config,
            config_manager=ConfigManager(path=str(root / "config.json")),
            model_client=fake,
            session_store=store,
        ),
        fake,
    )


class WorkspaceAccuracyTests(unittest.TestCase):
    def test_fast_does_not_invoke_accuracy_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as state_tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def greet():\n    pass\n", encoding="utf-8")
            session, _ = _make_session(AccuracyLevel.FAST, root, Path(state_tmp))
            with mock.patch(
                "axon.workspace.verifier.AccuracyEngine"
            ) as engine_cls:
                try:
                    asyncio.run(session.agent("rewrite greet"))
                finally:
                    session.close()
            engine_cls.assert_not_called()

    def test_thorough_invokes_accuracy_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as state_tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def greet():\n    pass\n", encoding="utf-8")
            session, _ = _make_session(AccuracyLevel.THOROUGH, root, Path(state_tmp))

            # Engine.verify is async; produce a passing AccuracyResult-like.
            class _FakeResult:
                passed = True
                layers_triggered = ["L1_forced_cot", "L2_executable"]
                escalation_reason = ""

            async def fake_verify(*args, **kwargs):
                return _FakeResult()

            with mock.patch(
                "axon.workspace.verifier.AccuracyEngine"
            ) as engine_cls:
                instance = engine_cls.return_value
                instance.verify = fake_verify
                try:
                    summary = asyncio.run(session.agent("rewrite greet"))
                finally:
                    session.close()
                engine_cls.assert_called_once()
            self.assertIn("app.py", summary.changed_files)


if __name__ == "__main__":
    unittest.main()
