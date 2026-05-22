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


_TURN1_ASSISTANT_MARKER = "TURN_ONE_DISTINCT_REPLY_MARKER_42"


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


class WorkspaceMultiTurnTests(unittest.TestCase):
    def test_second_turn_prompt_includes_first_turn_assistant_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as state_tmp:
            root = Path(tmp)
            (root / "app.py").write_text(
                "def login():\n    pass\n", encoding="utf-8"
            )
            config = WorkspaceSessionConfig(
                workspace_path=str(root),
                provider=ProviderProfile.OLLAMA,
                model="llama3.1:8b",
                mode=SessionMode.ASK,
                execution_mode=ExecutionMode.SANDBOX_COPY,
            )
            store = SessionStore(Path(state_tmp))
            fake = _FakeModel(
                responses=[
                    f"app.py defines login. {_TURN1_ASSISTANT_MARKER}",
                    "Sure, here is a refined answer.",
                ]
            )
            session = AxonSession(
                config,
                config_manager=ConfigManager(path=str(root / "config.json")),
                model_client=fake,
                session_store=store,
            )
            try:
                asyncio.run(session.ask("Where is login defined?"))
                asyncio.run(session.ask("Refine that answer."))
            finally:
                session.close()

            self.assertEqual(len(fake.seen_prompts), 2)
            second_prompt = fake.seen_prompts[1]
            # Turn-2 must carry forward the previous assistant reply.
            self.assertIn(_TURN1_ASSISTANT_MARKER, second_prompt)
            self.assertIn("Prior conversation", second_prompt)


if __name__ == "__main__":
    unittest.main()
