from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from axon.workspace.execution import GitWorktreeEnvironment, LiveWorkspaceEnvironment, SandboxCopyEnvironment


class WorkspaceExecutionTests(unittest.TestCase):
    def test_live_workspace_environment_can_discard_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "repo"
            source.mkdir()
            target = source / "module.py"
            target.write_text("value = 1\n", encoding="utf-8")

            env = LiveWorkspaceEnvironment(str(source))
            env.prepare()
            target.write_text("value = 2\n", encoding="utf-8")

            self.assertEqual(env.list_changed_files(), ["module.py"])
            self.assertIn("value = 2", env.diff())

            env.discard()
            self.assertEqual(target.read_text(encoding="utf-8"), "value = 1\n")
            env.cleanup()

    def test_sandbox_environment_apply_promotes_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "repo"
            source.mkdir()
            target = source / "module.py"
            target.write_text("value = 1\n", encoding="utf-8")

            env = SandboxCopyEnvironment(str(source))
            paths = env.prepare()
            (paths.working_path / "module.py").write_text("value = 3\n", encoding="utf-8")

            changed = env.apply()
            self.assertEqual(changed, ["module.py"])
            self.assertEqual(target.read_text(encoding="utf-8"), "value = 3\n")
            env.cleanup()

    @unittest.skipUnless(shutil.which("git") is not None, "git not installed")
    def test_git_worktree_environment_can_apply_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            file_path = repo / "module.py"
            file_path.write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True, text=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True, capture_output=True, text=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True, text=True)

            env = GitWorktreeEnvironment(str(repo))
            paths = env.prepare()
            (paths.working_path / "module.py").write_text("value = 4\n", encoding="utf-8")

            changed = env.apply()
            self.assertEqual(changed, ["module.py"])
            self.assertEqual(file_path.read_text(encoding="utf-8"), "value = 4\n")
            env.cleanup()


if __name__ == "__main__":
    unittest.main()
