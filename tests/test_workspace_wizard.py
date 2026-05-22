from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from axon.workspace.config import ConfigManager
from axon.workspace.wizard import (
    needs_first_time_setup,
    run_first_time_setup,
)


class WizardTests(unittest.TestCase):
    def test_skips_silently_in_non_tty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = ConfigManager(path=str(Path(tmp) / "config.json"))
            with mock.patch.object(sys.stdin, "isatty", return_value=False):
                # Patch detect_ollama_models to avoid hitting the actual binary
                with mock.patch(
                    "axon.workspace.wizard.detect_ollama_models",
                    return_value=[],
                ):
                    result = run_first_time_setup(manager)
            self.assertFalse(result.ran)
            self.assertEqual(result.configured_providers, [])

    def test_needs_setup_when_nothing_configured(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            manager = ConfigManager(path=str(Path(tmp) / "config.json"))
            saved = {
                key: os.environ.pop(key, None)
                for key in (
                    "ANTHROPIC_API_KEY",
                    "OPENAI_API_KEY",
                    "GROQ_API_KEY",
                    "OPENROUTER_API_KEY",
                )
            }
            try:
                with mock.patch(
                    "axon.workspace.wizard.detect_ollama_models",
                    return_value=[],
                ):
                    self.assertTrue(needs_first_time_setup(manager))
            finally:
                for key, value in saved.items():
                    if value is not None:
                        os.environ[key] = value

    def test_does_not_need_setup_when_ollama_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = ConfigManager(path=str(Path(tmp) / "config.json"))
            with mock.patch(
                "axon.workspace.wizard.detect_ollama_models",
                return_value=["llama3.1:8b"],
            ):
                self.assertFalse(needs_first_time_setup(manager))


if __name__ == "__main__":
    unittest.main()
