"""Execution environments for agentic workspace operations."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from axon.workspace.repository import DEFAULT_IGNORE_PATTERNS


@dataclass
class ExecutionPaths:
    source_path: Path
    working_path: Path
    backup_path: Path | None = None
    metadata: dict[str, str] | None = None


class WorkspaceExecutionEnvironment:
    """Base execution environment."""

    def __init__(self, workspace_path: str, ignore_patterns: list[str] | None = None) -> None:
        self.source_path = Path(workspace_path).resolve()
        self.ignore_patterns = ignore_patterns or list(DEFAULT_IGNORE_PATTERNS)
        self.paths: ExecutionPaths | None = None

    def prepare(self) -> ExecutionPaths:
        raise NotImplementedError

    def cleanup(self) -> None:
        raise NotImplementedError

    def apply(self) -> list[str]:
        raise NotImplementedError

    def discard(self) -> None:
        raise NotImplementedError

    def list_changed_files(self) -> list[str]:
        working = self.require_paths().working_path
        source = self.require_paths().source_path
        return sorted(_compare_trees(source, working, self.ignore_patterns))

    def diff(self) -> str:
        paths = self.require_paths()
        if _is_git_repo(paths.working_path):
            proc = subprocess.run(
                ["git", "diff", "--", "."],
                cwd=paths.working_path,
                text=True,
                capture_output=True,
                check=False,
            )
            if proc.stdout.strip():
                return proc.stdout
        return _build_unified_diff(paths.source_path, paths.working_path, self.ignore_patterns)

    def require_paths(self) -> ExecutionPaths:
        if self.paths is None:
            self.paths = self.prepare()
        return self.paths


class LiveWorkspaceEnvironment(WorkspaceExecutionEnvironment):
    """Runs directly in the selected workspace with a full backup copy."""

    def prepare(self) -> ExecutionPaths:
        backup = Path(tempfile.mkdtemp(prefix="axon-live-backup-"))
        _copy_workspace(self.source_path, backup, self.ignore_patterns)
        self.paths = ExecutionPaths(
            source_path=self.source_path,
            working_path=self.source_path,
            backup_path=backup,
            metadata={"mode": "live_workspace"},
        )
        return self.paths

    def cleanup(self) -> None:
        if self.paths and self.paths.backup_path:
            shutil.rmtree(self.paths.backup_path, ignore_errors=True)
        self.paths = None

    def list_changed_files(self) -> list[str]:
        paths = self.require_paths()
        assert paths.backup_path is not None
        return sorted(_compare_trees(paths.backup_path, paths.source_path, self.ignore_patterns))

    def diff(self) -> str:
        paths = self.require_paths()
        assert paths.backup_path is not None
        return _build_unified_diff(paths.backup_path, paths.source_path, self.ignore_patterns)

    def apply(self) -> list[str]:
        return self.list_changed_files()

    def discard(self) -> None:
        paths = self.require_paths()
        assert paths.backup_path is not None
        _restore_from_backup(paths.backup_path, paths.source_path, self.ignore_patterns)


class SandboxCopyEnvironment(WorkspaceExecutionEnvironment):
    """Runs in a temporary copy and copies approved changes back."""

    def prepare(self) -> ExecutionPaths:
        sandbox = Path(tempfile.mkdtemp(prefix="axon-sandbox-"))
        _copy_workspace(self.source_path, sandbox, self.ignore_patterns)
        self.paths = ExecutionPaths(
            source_path=self.source_path,
            working_path=sandbox,
            metadata={"mode": "sandbox_copy"},
        )
        return self.paths

    def cleanup(self) -> None:
        if self.paths:
            shutil.rmtree(self.paths.working_path, ignore_errors=True)
        self.paths = None

    def apply(self) -> list[str]:
        paths = self.require_paths()
        changed = self.list_changed_files()
        _promote_changes(paths.working_path, paths.source_path, changed)
        return changed

    def discard(self) -> None:
        if self.paths:
            shutil.rmtree(self.paths.working_path, ignore_errors=True)
            self.paths = self.prepare()


class GitWorktreeEnvironment(WorkspaceExecutionEnvironment):
    """Runs in an isolated git worktree when possible."""

    def __init__(self, workspace_path: str, ignore_patterns: list[str] | None = None) -> None:
        super().__init__(workspace_path, ignore_patterns)
        self._fallback: SandboxCopyEnvironment | None = None

    def prepare(self) -> ExecutionPaths:
        if not _is_git_repo(self.source_path):
            self._fallback = SandboxCopyEnvironment(str(self.source_path), self.ignore_patterns)
            self.paths = self._fallback.prepare()
            self.paths.metadata = {"mode": "sandbox_copy_fallback"}
            return self.paths

        worktree_root = Path(tempfile.gettempdir()) / "axon-worktrees"
        worktree_root.mkdir(parents=True, exist_ok=True)
        session_id = uuid.uuid4().hex[:10]
        worktree_path = worktree_root / session_id
        branch_name = f"axon/session/{session_id}"

        subprocess.run(
            ["git", "worktree", "add", "-b", branch_name, str(worktree_path), "HEAD"],
            cwd=self.source_path,
            text=True,
            capture_output=True,
            check=True,
        )
        self.paths = ExecutionPaths(
            source_path=self.source_path,
            working_path=worktree_path,
            metadata={"mode": "git_worktree", "branch": branch_name},
        )
        return self.paths

    def cleanup(self) -> None:
        if not self.paths:
            return
        if self._fallback is not None:
            self._fallback.cleanup()
            self._fallback = None
            self.paths = None
            return
        branch_name = (self.paths.metadata or {}).get("branch")
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(self.paths.working_path)],
            cwd=self.source_path,
            text=True,
            capture_output=True,
            check=False,
        )
        if branch_name:
            subprocess.run(
                ["git", "branch", "-D", branch_name],
                cwd=self.source_path,
                text=True,
                capture_output=True,
                check=False,
            )
        self.paths = None

    def apply(self) -> list[str]:
        if self._fallback is not None:
            return self._fallback.apply()
        paths = self.require_paths()
        changed = self.list_changed_files()
        _promote_changes(paths.working_path, paths.source_path, changed)
        return changed

    def discard(self) -> None:
        if self._fallback is not None:
            self._fallback.discard()
            return
        paths = self.require_paths()
        if _is_git_repo(paths.working_path):
            subprocess.run(
                ["git", "reset", "--hard", "HEAD"],
                cwd=paths.working_path,
                text=True,
                capture_output=True,
                check=False,
            )
            subprocess.run(
                ["git", "clean", "-fd"],
                cwd=paths.working_path,
                text=True,
                capture_output=True,
                check=False,
            )


def create_execution_environment(
    workspace_path: str,
    mode: str,
    ignore_patterns: list[str] | None = None,
) -> WorkspaceExecutionEnvironment:
    if mode == "live_workspace":
        return LiveWorkspaceEnvironment(workspace_path, ignore_patterns)
    if mode == "sandbox_copy":
        return SandboxCopyEnvironment(workspace_path, ignore_patterns)
    return GitWorktreeEnvironment(workspace_path, ignore_patterns)


def _copy_workspace(source: Path, target: Path, ignore_patterns: list[str]) -> None:
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*ignore_patterns))


def _restore_from_backup(backup: Path, target: Path, ignore_patterns: list[str]) -> None:
    current = set(_iter_files(target, ignore_patterns))
    original = set(_iter_files(backup, ignore_patterns))
    for rel in current - original:
        candidate = target / rel
        if candidate.exists():
            candidate.unlink()
    for rel in original:
        src = backup / rel
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _promote_changes(source_root: Path, target_root: Path, changed: list[str]) -> None:
    for rel in changed:
        src = source_root / rel
        dst = target_root / rel
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        elif dst.exists():
            dst.unlink()


def _iter_files(root: Path, ignore_patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if path.is_dir():
            continue
        rel = path.relative_to(root)
        rel_str = rel.as_posix()
        if any(part in ignore_patterns for part in rel.parts):
            continue
        if any(Path(rel_str).match(pattern) for pattern in ignore_patterns if "*" in pattern):
            continue
        files.append(rel)
    return files


def _compare_trees(source: Path, target: Path, ignore_patterns: list[str]) -> set[str]:
    source_files = {str(path.as_posix()) for path in _iter_files(source, ignore_patterns)}
    target_files = {str(path.as_posix()) for path in _iter_files(target, ignore_patterns)}
    changed = set()
    for rel in source_files | target_files:
        src = source / rel
        dst = target / rel
        if not src.exists() or not dst.exists():
            changed.add(rel)
            continue
        if src.read_bytes() != dst.read_bytes():
            changed.add(rel)
    return changed


def _build_unified_diff(source: Path, target: Path, ignore_patterns: list[str]) -> str:
    import difflib

    lines: list[str] = []
    for rel in sorted(_compare_trees(source, target, ignore_patterns)):
        src = source / rel
        dst = target / rel
        src_text = src.read_text(encoding="utf-8") if src.exists() else ""
        dst_text = dst.read_text(encoding="utf-8") if dst.exists() else ""
        lines.extend(
            difflib.unified_diff(
                src_text.splitlines(),
                dst_text.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
            )
        )
    return "\n".join(lines)


def _is_git_repo(path: Path) -> bool:
    return (path / ".git").exists() or subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=path,
        text=True,
        capture_output=True,
        check=False,
    ).returncode == 0
