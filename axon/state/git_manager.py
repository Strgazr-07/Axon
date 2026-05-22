"""Git-backed state management for task and agent isolation."""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class TaskGitContext:
    """Tracks git branches created for one task execution."""

    task_id: str
    task_branch: str
    base_branch: str
    pre_task_commit: str = ""
    agent_branches: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


@dataclass
class GitMergeResult:
    """Result of attempting to merge one agent branch into task branch."""

    success: bool
    conflicts: list[str] = field(default_factory=list)
    error: str = ""
    commit_sha: str = ""


class GitStateManager:
    """
    Manage task state with isolated branches.

    Behavior degrades safely when git is unavailable or repo is not initialized:
    operations become no-ops and return successful metadata where possible.
    """

    def __init__(
        self,
        repo_path: str = ".",
        base_branch: str = "main",
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.base_branch = base_branch
        self._git_available = shutil.which("git") is not None
        self._task_contexts: dict[str, TaskGitContext] = {}

        if not self._git_available:
            logger.warning("Git executable not found; GitStateManager running in no-op mode.")

    def begin_task(self, task_id: str) -> TaskGitContext:
        """Create an isolated task branch from base branch."""
        task_branch = f"axon/task/{task_id}"

        if self._is_active():
            self._run_git(["checkout", self.base_branch], allow_fail=True)
            pre_task_commit = self._run_git(["rev-parse", "HEAD"], capture=True).stdout.strip()
            self._run_git(["checkout", "-B", task_branch, self.base_branch])
        else:
            pre_task_commit = ""

        context = TaskGitContext(
            task_id=task_id,
            task_branch=task_branch,
            base_branch=self.base_branch,
            pre_task_commit=pre_task_commit,
        )
        self._task_contexts[task_id] = context
        return context

    def create_agent_branch(self, task_id: str, agent_id: str) -> str:
        """Create per-agent branch from task branch."""
        context = self._require_context(task_id)
        branch = f"axon/agent/{task_id}/{agent_id}"
        if self._is_active():
            self._run_git(["checkout", context.task_branch], allow_fail=True)
            self._run_git(["checkout", "-B", branch, context.task_branch])
        if branch not in context.agent_branches:
            context.agent_branches.append(branch)
        return branch

    def commit_agent_work(
        self,
        task_id: str,
        agent_branch: str,
        message: str,
        paths: list[str] | None = None,
    ) -> str:
        """Commit changes for one agent branch and return commit sha if available."""
        _ = self._require_context(task_id)
        if not self._is_active():
            return ""

        self._run_git(["checkout", agent_branch], allow_fail=True)
        if paths:
            self._run_git(["add", *paths], allow_fail=True)
        else:
            self._run_git(["add", "-A"], allow_fail=True)

        # Allow empty commit: important for deterministic lifecycle events.
        self._run_git(["commit", "--allow-empty", "-m", message], allow_fail=True)
        return self._run_git(["rev-parse", "HEAD"], capture=True).stdout.strip()

    def merge_agent_to_task(self, task_id: str, agent_branch: str) -> GitMergeResult:
        """Merge an agent branch back into the task branch with conflict detection."""
        context = self._require_context(task_id)
        if not self._is_active():
            return GitMergeResult(success=True)

        try:
            self._run_git(["checkout", context.task_branch], allow_fail=True)
            merge_proc = self._run_git(
                ["merge", "--no-ff", "--no-edit", agent_branch],
                check=False,
                capture=True,
            )
            if merge_proc.returncode != 0:
                conflicts = self._collect_conflicts()
                self._run_git(["merge", "--abort"], allow_fail=True)
                return GitMergeResult(
                    success=False,
                    conflicts=conflicts,
                    error=(merge_proc.stderr or merge_proc.stdout).strip(),
                )
            sha = self._run_git(["rev-parse", "HEAD"], capture=True).stdout.strip()
            return GitMergeResult(success=True, commit_sha=sha)
        except Exception as exc:
            return GitMergeResult(success=False, error=str(exc))

    def rollback_task(self, task_id: str) -> None:
        """Discard task branch and agent branches; return to base branch."""
        context = self._task_contexts.get(task_id)
        if not context:
            return
        if self._is_active():
            self._run_git(["checkout", context.base_branch], allow_fail=True)
            # NOTE: intentionally NO `git reset --hard` here.
            # A hard reset would destroy uncommitted edits to source files that
            # belong to the developer, not to the task being rolled back.
            # Branch deletion is sufficient — any agent commits are orphaned.
            for branch in context.agent_branches:
                self._run_git(["branch", "-D", branch], allow_fail=True)
            self._run_git(["branch", "-D", context.task_branch], allow_fail=True)

        self._task_contexts.pop(task_id, None)

    def finalize_task(self, task_id: str, merge_to_base: bool = False) -> None:
        """
        Finalize task branch lifecycle.

        If `merge_to_base=True`, task branch is merged into the base branch before cleanup.
        """
        context = self._task_contexts.get(task_id)
        if not context:
            return
        if self._is_active():
            if merge_to_base:
                self._run_git(["checkout", context.base_branch], allow_fail=True)
                self._run_git(
                    ["merge", "--no-ff", "--no-edit", context.task_branch],
                    allow_fail=True,
                )
            for branch in context.agent_branches:
                self._run_git(["branch", "-D", branch], allow_fail=True)
            self._run_git(["branch", "-D", context.task_branch], allow_fail=True)
            self._run_git(["checkout", context.base_branch], allow_fail=True)
        self._task_contexts.pop(task_id, None)

    def _is_active(self) -> bool:
        return self._git_available and (self.repo_path / ".git").exists()

    def _collect_conflicts(self) -> list[str]:
        if not self._is_active():
            return []
        proc = self._run_git(["diff", "--name-only", "--diff-filter=U"], check=False, capture=True)
        text = (proc.stdout or "").strip()
        if not text:
            return []
        return [line.strip() for line in text.splitlines() if line.strip()]

    def _require_context(self, task_id: str) -> TaskGitContext:
        context = self._task_contexts.get(task_id)
        if context is None:
            context = self.begin_task(task_id)
        return context

    def _run_git(
        self,
        args: list[str],
        *,
        check: bool = True,
        allow_fail: bool = False,
        capture: bool = False,
    ):
        if not self._git_available:
            raise RuntimeError("git executable not available")
        cmd = ["git", *args]
        proc = subprocess.run(
            cmd,
            cwd=self.repo_path,
            text=True,
            capture_output=True,   # always capture — never print git output to the terminal
            check=False,
        )
        if proc.returncode != 0 and check and not allow_fail:
            stderr = (proc.stderr or "").strip()
            stdout = (proc.stdout or "").strip()
            raise RuntimeError(f"git {' '.join(args)} failed: {stderr or stdout}")
        return proc
