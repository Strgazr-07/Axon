from __future__ import annotations

import asyncio
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from axon.llm.client import CompletionResult
from axon.workspace.config import ConfigManager
from axon.workspace.models import ApprovalState, ExecutionMode, ProviderProfile, SessionMode, WorkspaceSessionConfig
from axon.workspace.persistence import SessionStore
from axon.workspace.session import AxonSession


@dataclass
class FakeModelClient:
    responses: list[str]
    model: str = "fake/test-model"

    async def call(
        self,
        prompt: str,
        *,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> CompletionResult:
        if not self.responses:
            raise AssertionError(f"No fake response left for prompt: {prompt[:120]}")
        return CompletionResult(
            content=self.responses.pop(0),
            model=self.model,
            input_tokens=10,
            output_tokens=20,
            total_tokens=30,
            cost_usd=0.0,
        )


class WorkspaceSessionTests(unittest.TestCase):
    def test_session_ask_mode_returns_model_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as state_tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def login():\n    pass\n", encoding="utf-8")
            config = WorkspaceSessionConfig(
                workspace_path=str(root),
                provider=ProviderProfile.OLLAMA,
                model="llama3.1:8b",
                mode=SessionMode.ASK,
                execution_mode=ExecutionMode.SANDBOX_COPY,
            )
            store = SessionStore(Path(state_tmp))
            session = AxonSession(
                config,
                config_manager=ConfigManager(path=str(root / "config.json")),
                model_client=FakeModelClient(["Look at app.py for the login entrypoint."]),
                session_store=store,
            )
            try:
                summary = asyncio.run(session.ask("Where is login defined?"))
            finally:
                session.close()

            self.assertIn("app.py", summary.output)
            self.assertTrue(store.path_for(session.session_id).exists())
            self.assertTrue(session.get_history())

    def test_session_agent_mode_edits_and_applies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as state_tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def greet(name: str) -> str:\n    return 'hi'\n", encoding="utf-8")
            config = WorkspaceSessionConfig(
                workspace_path=str(root),
                provider=ProviderProfile.OLLAMA,
                model="llama3.1:8b",
                mode=SessionMode.AGENT,
                execution_mode=ExecutionMode.SANDBOX_COPY,
            )
            store = SessionStore(Path(state_tmp))
            fake = FakeModelClient([
                """
                {
                  "summary": "Update greet implementation",
                  "steps": ["Inspect app.py", "Rewrite greet"],
                  "files_to_inspect": ["app.py"],
                  "files_to_modify": ["app.py"],
                  "commands_to_run": [],
                  "acceptance_criteria": ["greet returns a personalized greeting"]
                }
                """,
                """
                {
                  "summary": "Write new app.py",
                  "changes": [
                    {
                      "path": "app.py",
                      "action": "write",
                      "content": "def greet(name: str) -> str:\\n    return f'hi {name}'\\n"
                    }
                  ]
                }
                """,
            ])
            session = AxonSession(
                config,
                config_manager=ConfigManager(path=str(root / "config.json")),
                model_client=fake,
                session_store=store,
            )
            try:
                summary = asyncio.run(session.agent("Make greet return the passed name."))
                self.assertIn("app.py", summary.changed_files)
                self.assertTrue(summary.validation_result.passed)
                self.assertTrue(summary.requires_apply)
                self.assertEqual(summary.approval_state, ApprovalState.PENDING)

                approved = session.approve()
                self.assertEqual(approved, ApprovalState.APPROVED)

                applied = session.apply()
                self.assertEqual(applied, ["app.py"])
                self.assertIn("hi {name}", (root / "app.py").read_text(encoding="utf-8"))
            finally:
                session.close()

    def test_session_can_resume_from_saved_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as state_tmp:
            root = Path(tmp)
            (root / "service.py").write_text("def run():\n    return 1\n", encoding="utf-8")
            config = WorkspaceSessionConfig(
                workspace_path=str(root),
                provider=ProviderProfile.OLLAMA,
                model="qwen2.5:1.5b",
                mode=SessionMode.ASK,
                execution_mode=ExecutionMode.SANDBOX_COPY,
            )
            store = SessionStore(Path(state_tmp))
            session = AxonSession(
                config,
                config_manager=ConfigManager(path=str(root / "config.json")),
                model_client=FakeModelClient(["service.py is the entrypoint."]),
                session_store=store,
            )
            try:
                asyncio.run(session.ask("Where is run defined?"))
                session_id = session.session_id
            finally:
                session.close()

            record = store.load(session_id)
            self.assertIsNotNone(record)
            resumed = AxonSession(
                config,
                config_manager=ConfigManager(path=str(root / "config.json")),
                model_client=FakeModelClient(["Resumed answer."]),
                record=record,
                session_store=store,
            )
            try:
                self.assertEqual(resumed.session_id, session_id)
                self.assertTrue(resumed.get_history())
            finally:
                resumed.close()


if __name__ == "__main__":
    unittest.main()
