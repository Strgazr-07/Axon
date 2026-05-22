"""axon MCP server.

Exposes the workspace coding agent over the Model Context Protocol so it can
be invoked from Claude Code, Cursor, or any other MCP-compatible host.

A single session is held in-process and scoped to one workspace at a time. The
host calls ``set_workspace`` first (or relies on the ``--workspace`` flag the
CLI passes through), then drives the agent through the ``ask``/``plan``/
``agent`` tools.

This module is import-light: it does not import ``mcp`` at module top-level so
that ``axon`` can be imported even when the optional ``[mcp]`` extra is
not installed. Calling :func:`build_server` (or :func:`run_stdio`) requires
``pip install axon[mcp]``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from axon.workspace.config import ConfigManager
from axon.workspace.models import (
    AccuracyLevel,
    ExecutionMode,
    ProviderProfile,
    SessionMode,
    WorkspaceSessionConfig,
)
from axon.workspace.session import AxonSession


class _SessionHandle:
    """Lazy holder for the active workspace session."""

    def __init__(self) -> None:
        self._session: AxonSession | None = None
        self._workspace: Path | None = None
        self._provider: ProviderProfile = ProviderProfile.OLLAMA
        self._model: str = ""
        self._accuracy: AccuracyLevel = AccuracyLevel.FAST
        self._execution_mode: ExecutionMode = ExecutionMode.GIT_WORKTREE

    def set_workspace(
        self,
        workspace: str,
        provider: str | None = None,
        model: str | None = None,
        accuracy: str | None = None,
        execution_mode: str | None = None,
    ) -> dict[str, Any]:
        path = Path(workspace).expanduser().resolve()
        if not path.exists() or not path.is_dir():
            raise ValueError(f"Workspace path does not exist or is not a directory: {path}")
        if provider:
            self._provider = ProviderProfile(provider.lower())
        if model is not None:
            self._model = model or ""
        if accuracy:
            self._accuracy = AccuracyLevel(accuracy.lower())
        if execution_mode:
            self._execution_mode = ExecutionMode(execution_mode.lower())

        # Tear down previous session if any
        if self._session is not None:
            try:
                self._session.close()
            except Exception:  # noqa: BLE001
                pass
            self._session = None

        config = WorkspaceSessionConfig(
            workspace_path=str(path),
            provider=self._provider,
            model=self._model,
            mode=SessionMode.AGENT,
            accuracy_level=self._accuracy,
            execution_mode=self._execution_mode,
        )
        self._session = AxonSession(config=config, config_manager=ConfigManager())
        self._workspace = path
        return {
            "session_id": self._session.session_id,
            "workspace": str(path),
            "provider": self._provider.value,
            "model": self._session.record.model,
            "accuracy": self._accuracy.value,
            "execution_mode": self._execution_mode.value,
        }

    def require(self) -> AxonSession:
        if self._session is None:
            raise RuntimeError(
                "No active workspace. Call set_workspace(path=...) first."
            )
        return self._session


def build_server(default_workspace: str | None = None) -> Any:
    """Construct and return a configured ``FastMCP`` server.

    Optional ``default_workspace`` pre-binds the session to a workspace so the
    host doesn't have to call ``set_workspace`` explicitly.
    """
    from mcp.server.fastmcp import FastMCP  # local import — keeps mcp optional

    mcp = FastMCP(
        name="axon",
        instructions=(
            "axon is a repo-aware coding agent. Call set_workspace(path) "
            "first to bind to a directory, then use ask/plan/agent to drive it."
        ),
    )
    handle = _SessionHandle()

    if default_workspace:
        try:
            handle.set_workspace(default_workspace)
        except Exception:  # noqa: BLE001 — surfaced via tool calls instead
            pass

    @mcp.tool()
    def set_workspace(
        path: str,
        provider: str = "ollama",
        model: str | None = None,
        accuracy: str = "fast",
        execution_mode: str = "git_worktree",
    ) -> dict[str, Any]:
        """Bind the server to a workspace directory.

        Args:
            path: Absolute path to the project root.
            provider: ollama | openai | anthropic | groq | openrouter
            model: Model name within the provider (None = provider default).
            accuracy: fast | standard | thorough
            execution_mode: git_worktree | live_workspace | sandbox_copy
        """
        return handle.set_workspace(
            workspace=path,
            provider=provider,
            model=model,
            accuracy=accuracy,
            execution_mode=execution_mode,
        )

    @mcp.tool()
    async def ask(prompt: str) -> dict[str, Any]:
        """Answer a repo-grounded question. No code changes are made."""
        session = handle.require()
        summary = await session.ask(prompt)
        return {"output": summary.output, "session_id": session.session_id}

    @mcp.tool()
    async def plan(prompt: str) -> dict[str, Any]:
        """Propose a change plan in natural language without editing files."""
        session = handle.require()
        summary = await session.plan(prompt)
        return {"output": summary.output, "session_id": session.session_id}

    @mcp.tool()
    async def agent(prompt: str) -> dict[str, Any]:
        """Run the autonomous editing agent.

        Inspects the repo, plans, edits in an isolated working tree, validates,
        and repairs on failure. Returns a summary including the pending diff.
        """
        session = handle.require()
        summary = await session.agent(prompt)
        diff = session.get_diff() or ""
        return {
            "output": summary.output,
            "session_id": session.session_id,
            "changed_files": session.get_changed_files(),
            "diff": diff[:20_000],
            "approval_state": session.record.approval_state.value,
        }

    @mcp.tool()
    def diff(path: str | None = None) -> str:
        """Return the pending unified diff (optionally scoped to one file)."""
        session = handle.require()
        return session.get_diff(path) if path else (session.get_diff() or "")

    @mcp.tool()
    def safety_review() -> list[dict[str, str]]:
        """Scan the pending diff for risky patterns (secrets, rm -rf, etc)."""
        return handle.require().safety_review()

    @mcp.tool()
    def approve() -> str:
        """Mark the pending change set approved."""
        return handle.require().approve().value

    @mcp.tool()
    def apply(force: bool = False) -> dict[str, Any]:
        """Apply the pending change set to the workspace.

        Blocks if ``safety_review`` reports any blockers unless ``force=True``.
        """
        session = handle.require()
        findings = session.safety_review()
        blockers = [f for f in findings if f.get("level") == "blocker"]
        if blockers and not force:
            return {
                "applied": [],
                "blocked": True,
                "findings": findings,
                "message": (
                    f"{len(blockers)} blocker(s) detected. Re-run with force=True."
                ),
            }
        changed = session.apply()
        return {"applied": changed, "blocked": False, "findings": findings}

    @mcp.tool()
    def reject() -> str:
        """Discard the pending change set."""
        return handle.require().reject().value

    @mcp.tool()
    def status() -> dict[str, Any]:
        """Return session status: mode, accuracy, pending changes, costs."""
        session = handle.require()
        model = session.model
        return {
            "session_id": session.session_id,
            "workspace": session.config.workspace_path,
            "mode": session.config.mode.value,
            "accuracy": session.config.accuracy_level.value,
            "execution_mode": session.config.execution_mode.value,
            "pending_files": session.get_changed_files(),
            "approval_state": session.record.approval_state.value,
            "tokens_used": int(getattr(model, "total_tokens_used", 0) or 0),
            "cost_usd": float(getattr(model, "total_cost_usd", 0.0) or 0.0),
        }

    @mcp.tool()
    def memory_list() -> list[dict[str, Any]]:
        """List stored memory crystals (learned rules / heuristics)."""
        session = handle.require()
        out = []
        for c in session.memory.list_crystals():
            out.append({
                "id": c.id,
                "rule": c.rule,
                "scope": c.scope.value,
                "confidence": c.confidence,
            })
        return out

    @mcp.tool()
    def memory_add(rule: str, scope: str = "global", confidence: float = 0.6) -> dict[str, Any]:
        """Add a memory crystal that will be recalled on relevant future tasks."""
        from axon.memory.models import CrystalScope

        session = handle.require()
        try:
            scope_enum = CrystalScope(scope.lower())
        except ValueError as exc:
            raise ValueError(
                f"Unknown scope '{scope}'. Use one of: "
                + ", ".join(s.value for s in CrystalScope)
            ) from exc
        crystal = session.memory.add_crystal(
            rule=rule, scope=scope_enum, confidence=confidence
        )
        return {"id": crystal.id, "rule": crystal.rule, "scope": crystal.scope.value}

    return mcp


def run_stdio(default_workspace: str | None = None) -> None:
    """Launch the MCP server over stdio transport. Blocks until the host exits."""
    server = build_server(default_workspace=default_workspace)
    asyncio.run(server.run_stdio_async())
