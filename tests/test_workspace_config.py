from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from axon.workspace.config import AppConfig, ConfigManager, ProviderConfig, detect_ollama_models
from axon.workspace.models import ProviderProfile


class WorkspaceConfigTests(unittest.TestCase):
    def test_config_manager_persists_and_env_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            manager = ConfigManager(path=str(config_path))
            config = AppConfig()
            config.providers["openai"] = ProviderConfig(
                provider=ProviderProfile.OPENAI,
                api_key="stored-key",
                base_url="https://example.test/v1",
                default_model="gpt-4o-mini",
            )
            manager.save(config)

            loaded = manager.load()
            self.assertEqual(loaded.providers["openai"].api_key, "stored-key")

            old = __import__("os").environ.get("OPENAI_API_KEY")
            __import__("os").environ["OPENAI_API_KEY"] = "env-key"
            try:
                resolved = manager.resolve_provider(ProviderProfile.OPENAI, "gpt-4o-mini")
            finally:
                if old is None:
                    __import__("os").environ.pop("OPENAI_API_KEY", None)
                else:
                    __import__("os").environ["OPENAI_API_KEY"] = old

            self.assertEqual(resolved.api_key, "env-key")
            self.assertEqual(resolved.base_url, "https://example.test/v1")

    def test_record_workspace_dedupes_recent_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = ConfigManager(path=str(Path(tmp) / "config.json"))
            manager.record_workspace("C:/repo-a")
            manager.record_workspace("C:/repo-b")
            manager.record_workspace("C:/repo-a")
            loaded = manager.load()
            self.assertEqual(loaded.recent_workspaces, ["C:/repo-a", "C:/repo-b"])

    def test_detect_ollama_models_prefers_non_embedding_models(self) -> None:
        fake_output = (
            "NAME                       ID              SIZE      MODIFIED\n"
            "nomic-embed-text:latest    0a109f422b47    274 MB    13 days ago\n"
            "qwen2.5:1.5b               65ec06548149    986 MB    6 weeks ago\n"
            "minimax-m2.5:cloud         c0d5751c800f    -         6 weeks ago\n"
        )

        class Result:
            returncode = 0
            stdout = fake_output

        with patch("axon.workspace.config.subprocess.run", return_value=Result()):
            self.assertEqual(
                detect_ollama_models(),
                ["qwen2.5:1.5b", "minimax-m2.5:cloud"],
            )


if __name__ == "__main__":
    unittest.main()
