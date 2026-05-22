"""Workspace-aware coding session with ask/plan/agent modes."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import sys
import uuid

logger = logging.getLogger(__name__)
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from axon.agents.critic import CriticAgent, CriticResult, _APPROVE_FAST as CRITIC_FAST
from axon.llm.client import CompletionResult
from axon.llm.router import ModelClient
from axon.llm.tiered import OperationTier, TieredRouter
from axon.memory.models import CrystalScope
from axon.memory.runtime import MemoryRuntime
from axon.observability.audit import AuditLog
from axon.workspace.config import ConfigManager, app_data_dir, detect_ollama_models
from axon.workspace.execution import WorkspaceExecutionEnvironment, create_execution_environment
from axon.workspace.models import (
    AccuracyLevel,
    AgentRunSummary,
    ApprovalState,
    ExecutionAttempt,
    ExecutionMode,
    ImpactReport,
    ModelBudget,
    PendingChangeSet,
    ProviderProfile,
    SessionHistoryEntry,
    SessionMode,
    SessionRecord,
    ValidationCheck,
    ValidationPlan,
    ValidationResult,
    WorkspaceSessionConfig,
)
from axon.workspace.persistence import SessionStore
from axon.workspace.repository import DEFAULT_IGNORE_PATTERNS, RepoMap, RepoMapBuilder
from axon.workspace.validation import ValidationPlanner


ASK_SYSTEM_PROMPT = """You are axon, a repo-aware coding assistant.
Answer using the provided workspace context only.
Be concrete, cite file paths, and suggest next edits or commands when useful.
Do not claim to have changed files in ask mode."""

PLAN_SYSTEM_PROMPT = """You are axon, a coding planner.
Produce an implementation plan grounded in the provided workspace context.
Focus on touched files, integration points, checks to run, and risks."""

AGENT_PLAN_SYSTEM_PROMPT = """You are axon, a coding agent planner.
Return JSON only.
Plan the minimum file reads, file edits, and checks needed to satisfy the task.
Prefer patch-safe changes first.
Schema:
{
  "summary": "short summary",
  "steps": ["step"],
  "files_to_inspect": ["relative/path.py"],
  "files_to_modify": ["relative/path.py"],
  "commands_to_run": ["python -m py_compile file.py"],
  "acceptance_criteria": ["criterion"]
}"""

AGENT_EDIT_SYSTEM_PROMPT = """You are axon, a coding agent.
Return JSON only.
Given the task, repo context, and file contents, propose the smallest safe changes.
Prefer action=replace_text when possible, then append, then write.
Schema:
{
  "summary": "short summary",
  "changes": [
    {
      "path": "relative/path.py",
      "action": "replace_text|append|write",
      "target": "existing text when replacing",
      "replacement": "new text when replacing",
      "content": "full file content for write or appended text for append"
    }
  ]
}"""

REPAIR_SYSTEM_PROMPT = """You are axon, repairing a failed coding attempt.
Return JSON only.
Use the validation failures to propose a minimal fix.
Use the same schema as before:
{
  "summary": "short summary",
  "changes": [
    {
      "path": "relative/path.py",
      "action": "replace_text|append|write",
      "target": "existing text when replacing",
      "replacement": "new text when replacing",
      "content": "full file content for write or appended text for append"
    }
  ]
}"""


@dataclass
class WorkspaceTooling:
    """Local file and command operations inside one execution environment."""

    environment: WorkspaceExecutionEnvironment
    blocked_reasons: list[str]

    @property
    def working_path(self) -> Path:
        return self.environment.require_paths().working_path

    def read_file(self, rel_path: str) -> str:
        return (self.working_path / rel_path).read_text(encoding="utf-8")

    def write_file(self, rel_path: str, content: str) -> None:
        path = self.working_path / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def append_file(self, rel_path: str, content: str) -> None:
        path = self.working_path / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        path.write_text(existing + content, encoding="utf-8")

    def replace_text(self, rel_path: str, target: str, replacement: str) -> bool:
        path = self.working_path / rel_path
        if not path.exists():
            return False
        existing = path.read_text(encoding="utf-8")
        if target not in existing:
            return False
        path.write_text(existing.replace(target, replacement, 1), encoding="utf-8")
        return True

    def run_command(self, command: str) -> ValidationCheck:
        if not self._is_allowed_command(command):
            reason = f"Blocked command by policy: {command}"
            self.blocked_reasons.append(reason)
            return ValidationCheck(name=command, command=command, status="blocked", stderr=reason)

        proc = subprocess.run(
            command,
            cwd=self.working_path,
            text=True,
            capture_output=True,
            shell=True,
            check=False,
        )
        status = "passed" if proc.returncode == 0 else "failed"
        return ValidationCheck(
            name=command,
            command=command,
            status=status,
            exit_code=proc.returncode,
            stdout=proc.stdout[-4000:],
            stderr=proc.stderr[-4000:],
        )

    @staticmethod
    def _is_allowed_command(command: str) -> bool:
        parts = shlex.split(command, posix=os.name != "nt")
        if not parts:
            return False
        first = parts[0].strip("'\"").lower()
        first_name = Path(first).name.lower()
        allowed = {
            "python",
            sys.executable.lower(),
            Path(sys.executable).name.lower(),
            "pytest",
            "pip",
            "uv",
            "poetry",
            "npm",
            "pnpm",
            "yarn",
            "ruff",
            "mypy",
        }
        blocked_terms = {
            "deploy",
            "publish",
            "kubectl",
            "helm",
            "terraform",
            "ssh",
            "scp",
            "curl",
            "wget",
            "rm ",
            " del ",
            "format",
        }
        lowered = f" {command.lower()} "
        if any(term in lowered for term in blocked_terms):
            return False
        return first in allowed or first_name in allowed


class AxonSession:
    """Persistent workspace session for ask/plan/agent workflows."""

    def __init__(
        self,
        config: WorkspaceSessionConfig,
        *,
        config_manager: ConfigManager | None = None,
        model_client: ModelClient | None = None,
        record: SessionRecord | None = None,
        session_store: SessionStore | None = None,
    ) -> None:
        self.config = config
        self.config_manager = config_manager or ConfigManager()
        self.session_store = session_store or SessionStore(app_data_dir() / "sessions")
        self.validation_planner = ValidationPlanner()
        provider_config = self.config_manager.resolve_provider(config.provider, config.model)
        raw_requested_model = config.model or provider_config.default_model
        resolved_model = _resolve_model_name(config.provider, raw_requested_model)
        self.model = model_client or ModelClient(
            model=resolved_model,
            api_key=provider_config.api_key or None,
            base_url=provider_config.base_url or None,
        )
        self.provider_config = provider_config
        self.resolution_note = _build_resolution_note(
            provider=config.provider,
            requested_model=raw_requested_model,
            resolved_model=resolved_model,
            config_path=self.config_manager.path,
        )
        self.repo_builder = RepoMapBuilder(
            workspace_path=str(config.workspace),
            ignore_patterns=config.ignore_patterns or list(DEFAULT_IGNORE_PATTERNS),
        )
        self.repo_map: RepoMap = self.repo_builder.build()
        self.environment: WorkspaceExecutionEnvironment | None = None
        self.last_summary: AgentRunSummary | None = None
        self.last_retrieved_context: Any = None
        self.blocked_reasons: list[str] = []
        self.command_history: list[str] = []
        self.session_id = record.session_id if record else f"session-{uuid.uuid4().hex[:8]}"
        self.record = record or SessionRecord(
            session_id=self.session_id,
            workspace_path=str(config.workspace),
            provider=config.provider,
            model=resolved_model,
            mode=config.mode,
            execution_mode=config.execution_mode,
        )
        self.last_summary = self.record.last_summary
        self.command_history = list(self.record.command_history)
        self.config_manager.record_workspace(str(config.workspace))
        audit_dir = app_data_dir() / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log = AuditLog(path=str(audit_dir / f"{self.session_id}.jsonl"))
        self.memory = MemoryRuntime()
        self._progress_callback: Any = None  # set by CLI spinner
        self.tiered_router = TieredRouter(
            budget=config.model_budget,
            provider=config.provider,
            standard_client=self.model,
            client_factory=self._make_tiered_client,
        )
        self._persist()

    @classmethod
    def resume(
        cls,
        session_id: str,
        *,
        config_manager: ConfigManager | None = None,
    ) -> "AxonSession | None":
        manager = config_manager or ConfigManager()
        store = SessionStore(app_data_dir() / "sessions")
        record = store.load(session_id)
        if record is None:
            return None
        config = WorkspaceSessionConfig(
            workspace_path=record.workspace_path,
            provider=record.provider,
            model=record.model,
            mode=record.mode,
            execution_mode=record.execution_mode,
        )
        return cls(config, config_manager=manager, record=record)

    @classmethod
    def resume_latest(
        cls,
        workspace_path: str | None = None,
        *,
        config_manager: ConfigManager | None = None,
    ) -> "AxonSession | None":
        manager = config_manager or ConfigManager()
        store = SessionStore(app_data_dir() / "sessions")
        record = store.latest_for_workspace(workspace_path) if workspace_path else next(iter(store.list_recent(limit=1)), None)
        if record is None:
            return None
        config = WorkspaceSessionConfig(
            workspace_path=record.workspace_path,
            provider=record.provider,
            model=record.model,
            mode=record.mode,
            execution_mode=record.execution_mode,
        )
        return cls(config, config_manager=manager, record=record)

    @staticmethod
    def list_recent_sessions(limit: int = 10) -> list[SessionRecord]:
        return SessionStore(app_data_dir() / "sessions").list_recent(limit=limit)

    def list_available_models(self) -> list[str]:
        from axon.workspace.config import fetch_provider_models

        return fetch_provider_models(
            self.config.provider,
            api_key=self.provider_config.api_key or None,
        )

    def list_providers(self) -> list[str]:
        return [item.value for item in ProviderProfile]

    def get_history(self, limit: int = 20) -> list[SessionHistoryEntry]:
        return list(self.record.history[-limit:])

    def list_files(self, query: str = "", limit: int = 20) -> list[str]:
        normalized = query.strip().lower()
        if normalized:
            context = self.repo_builder.retrieve(self.repo_map, query, max_files=limit)
            return [item.path for item in context.files]
        return [item.path for item in self.repo_map.files[:limit]]

    def recent_sessions(self, limit: int = 10) -> list[SessionRecord]:
        return self.session_store.list_recent(limit=limit)

    async def ask(self, prompt: str) -> AgentRunSummary:
        self._emit("ask")
        self._record_history("user", prompt)
        context = self.repo_builder.retrieve(self.repo_map, prompt, max_files=self.config.max_context_files)
        self.last_retrieved_context = context
        turn_context = self._build_turn_context()
        rendered = _render_context_prompt(prompt, context, include_contents=True)
        if turn_context:
            rendered = f"{turn_context}\n\n{rendered}"
        memory_prefix = self._recall_memory_prefix(prompt)
        if memory_prefix:
            rendered = f"{memory_prefix}{rendered}"
        output = await self._complete(
            system=ASK_SYSTEM_PROMPT,
            prompt=rendered,
        )
        summary = AgentRunSummary(
            session_id=self.session_id,
            mode=SessionMode.ASK,
            output=output.content,
            working_path=str(self.config.workspace),
            execution_mode=self.config.execution_mode,
            approval_state=self.record.approval_state,
            history=list(self.record.history[-12:]),
            command_history=list(self.command_history[-12:]),
            attempts=list(self.record.attempts),
        )
        self._finalize_summary(summary, assistant_output=output.content)
        return summary

    async def plan(self, prompt: str) -> AgentRunSummary:
        self._emit("plan")
        self._record_history("user", prompt)
        context = self.repo_builder.retrieve(self.repo_map, prompt, max_files=self.config.max_context_files)
        self.last_retrieved_context = context
        turn_context = self._build_turn_context()
        rendered = _render_context_prompt(prompt, context, include_contents=True)
        if turn_context:
            rendered = f"{turn_context}\n\n{rendered}"
        memory_prefix = self._recall_memory_prefix(prompt)
        if memory_prefix:
            rendered = f"{memory_prefix}{rendered}"
        output = await self._complete(
            system=PLAN_SYSTEM_PROMPT,
            prompt=rendered,
        )
        summary = AgentRunSummary(
            session_id=self.session_id,
            mode=SessionMode.PLAN,
            output=output.content,
            working_path=str(self.config.workspace),
            execution_mode=self.config.execution_mode,
            approval_state=self.record.approval_state,
            history=list(self.record.history[-12:]),
            command_history=list(self.command_history[-12:]),
            attempts=list(self.record.attempts),
        )
        self._finalize_summary(summary, assistant_output=output.content)
        return summary

    async def agent(self, prompt: str) -> AgentRunSummary:
        self._emit("inspect")
        self._record_history("user", prompt)
        self.record.attempts = []
        self.blocked_reasons = []
        environment = self._ensure_environment()
        tooling = WorkspaceTooling(environment=environment, blocked_reasons=self.blocked_reasons)
        context = self.repo_builder.retrieve(self.repo_map, prompt, max_files=self.config.max_context_files)
        self.last_retrieved_context = context
        inspect_files = [item.path for item in context.files]
        self._record_attempt("inspect", "Selected relevant workspace context.", files_considered=inspect_files)

        self._emit("plan")
        plan_payload = await self._agent_plan(prompt, context)
        plan_summary = str(plan_payload.get("summary", "")).strip()
        plan_files = list(dict.fromkeys([*inspect_files, *[str(item) for item in plan_payload.get("files_to_inspect", [])]]))
        self._record_attempt("plan", plan_summary or "Planned change set.", files_considered=plan_files)

        self._emit("edit")
        extra_context = self._collect_files(plan_payload.get("files_to_inspect", []), tooling)
        edit_payload = await self._agent_edit(prompt, context, plan_payload, extra_context)

        # Optional pre-apply verification via AccuracyEngine when the user
        # opted into STANDARD or THOROUGH accuracy.
        verifier_notes: list[str] = []
        if self.config.accuracy_level != AccuracyLevel.FAST and edit_payload.get("changes"):
            from axon.workspace.verifier import WorkspaceVerifier

            verifier = WorkspaceVerifier(self.model, self.config.accuracy_level)
            verified = await verifier.verify_edit(edit_payload)
            verifier_notes = list(verified.notes)
            if not verified.passed and verified.failures:
                # Inject failures into a synthetic validation result and
                # let the existing repair loop handle it.
                logger.info(
                    "Accuracy verifier rejected edit: %s",
                    "; ".join(verified.failures),
                )
                self._record_attempt(
                    "verify",
                    f"Accuracy={self.config.accuracy_level.value}: rejected "
                    f"({len(verified.failures)} failure(s)).",
                    files_considered=[c.get("path", "") for c in edit_payload.get("changes", [])],
                    blocked_reasons=verified.failures,
                )
                # Replace edit_payload with empty so apply is a no-op; let
                # repair loop produce a corrected proposal next iteration.
                edit_payload = {"summary": "rejected by accuracy verifier", "changes": []}
            else:
                self._record_attempt(
                    "verify",
                    f"Accuracy={self.config.accuracy_level.value}: passed "
                    f"(layers: {', '.join(set(verified.layers_triggered)) or 'none'}).",
                    files_considered=[c.get("path", "") for c in edit_payload.get("changes", [])],
                )

        self._emit("validate")
        changed_by_edit = self._apply_changes(edit_payload, tooling)
        changed_files = environment.list_changed_files()
        impact = self._build_impact_report(changed_files, tooling)
        validation_plan = self._build_validation_plan(changed_files, impact, plan_payload)
        validation = self._run_validation(validation_plan, tooling)
        self._record_attempt(
            "edit",
            str(edit_payload.get("summary", "")).strip() or "Applied initial edits.",
            files_considered=plan_files,
            files_changed=changed_by_edit or changed_files,
            validation_summary=validation.summary,
        )
        self._record_attempt(
            "validate",
            "Ran targeted validation after initial edits.",
            files_considered=impact.related_tests or changed_files,
            files_changed=changed_files,
            validation_summary=validation.summary,
            blocked_reasons=list(self.blocked_reasons),
        )

        attempts = 0
        while not validation.passed and attempts < self.config.max_retries:
            attempts += 1
            self._emit("repair")
            failure_reason = self._classify_validation_failure(validation)
            self._record_attempt(
                "diagnose",
                f"Validation failed due to {failure_reason}.",
                files_considered=impact.related_files or changed_files,
                files_changed=changed_files,
                validation_summary=validation.summary,
                blocked_reasons=list(self.blocked_reasons),
            )
            repair_payload = await self._repair(prompt, plan_payload, validation, tooling, impact)
            repaired_files = self._apply_changes(repair_payload, tooling)
            changed_files = environment.list_changed_files()
            impact = self._build_impact_report(changed_files, tooling)
            validation_plan = self._build_validation_plan(changed_files, impact, plan_payload)
            validation = self._run_validation(validation_plan, tooling)
            self._record_attempt(
                "repair",
                f"{failure_reason}: {str(repair_payload.get('summary', '')).strip() or 'Applied repair pass.'}",
                files_considered=impact.related_files,
                files_changed=repaired_files or changed_files,
                validation_summary=validation.summary,
                blocked_reasons=list(self.blocked_reasons),
            )
            self._record_attempt(
                "validate",
                "Re-ran targeted validation after repair.",
                files_considered=impact.related_tests or changed_files,
                files_changed=changed_files,
                validation_summary=validation.summary,
                blocked_reasons=list(self.blocked_reasons),
            )

        diff = environment.diff()

        # Adversarial critic review — runs after validation, before the diff is shown
        self._emit("critic")
        critic_result = await self._run_critic(diff=diff, prompt=prompt)
        if critic_result.has_blockers() and attempts < self.config.max_retries:
            # Critic found blockers — feed them back into a repair pass
            repair_payload = await self._critic_repair(prompt, plan_payload, critic_result, tooling, impact)
            repaired_files = self._apply_changes(repair_payload, tooling)
            changed_files = environment.list_changed_files()
            diff = environment.diff()
            self._record_attempt(
                "critic-repair",
                f"Critic found {len(critic_result.blockers)} blocker(s); applied targeted fix.",
                files_considered=impact.related_files,
                files_changed=repaired_files or changed_files,
                validation_summary=validation.summary,
            )
            critic_result = await self._run_critic(diff=diff, prompt=prompt)

        approval_state = ApprovalState.PENDING if changed_files else ApprovalState.NONE
        self.record.approval_state = approval_state
        self.record.pending_change_set = PendingChangeSet(
            changed_files=list(changed_files),
            diff=diff,
            approval_state=approval_state,
            validation_summary=validation.summary,
            updated_at=datetime.utcnow(),
        )
        output = self._render_agent_summary(
            prompt, plan_payload, changed_files, impact, validation, diff, critic_result
        )
        self._record_attempt(
            "summarize",
            "Prepared final agent summary.",
            files_considered=impact.related_files,
            files_changed=changed_files,
            validation_summary=validation.summary,
            blocked_reasons=list(self.blocked_reasons),
        )
        summary = AgentRunSummary(
            session_id=self.session_id,
            mode=SessionMode.AGENT,
            output=output,
            changed_files=changed_files,
            diff=diff,
            impact_report=impact,
            validation_result=validation,
            requires_apply=self.config.execution_mode != ExecutionMode.LIVE_WORKSPACE and bool(changed_files),
            working_path=str(environment.require_paths().working_path),
            plan_summary=plan_summary,
            blocked_reasons=list(self.blocked_reasons),
            execution_mode=self.config.execution_mode,
            approval_state=approval_state,
            attempts=list(self.record.attempts),
            history=list(self.record.history[-20:]),
            command_history=list(self.command_history[-20:]),
            critic_verdict=critic_result.verdict,
            critic_summary=critic_result.critique_summary,
            critic_issues=[
                {"severity": i.severity, "file": i.file, "description": i.description, "suggestion": i.suggestion}
                for i in critic_result.issues
            ],
        )
        self._finalize_summary(summary, assistant_output=output, checks=validation.checks)

        # Auto-crystallization — learn from this run for future sessions
        if validation.passed and changed_files:
            self._auto_crystallize(prompt=prompt, changed_files=list(changed_files), validation=validation)

        return summary

    async def run(self, prompt: str) -> AgentRunSummary:
        if self.config.mode == SessionMode.ASK:
            return await self.ask(prompt)
        if self.config.mode == SessionMode.PLAN:
            return await self.plan(prompt)
        return await self.agent(prompt)

    def get_diff(self, file_path: str | None = None) -> str:
        if self.record.pending_change_set.diff:
            full = self.record.pending_change_set.diff
        elif self.environment is not None:
            full = self.environment.diff()
        else:
            full = ""
        if not file_path:
            return full
        from axon.workspace.hunks import filter_diff_by_path

        scoped = filter_diff_by_path(full, file_path)
        return scoped or f"No changes found for: {file_path}"

    def apply_partial(self, file_path: str, hunk_indices: list[int]) -> list[str]:
        """Apply only specific hunks of one file. Reverts the rest before apply().

        Blocked in SANDBOX_COPY mode (no clean way to keep partial state).
        """
        if self.config.execution_mode == ExecutionMode.SANDBOX_COPY:
            raise RuntimeError(
                "Partial hunk apply is not supported in sandbox_copy mode. "
                "Switch with /execution-mode git_worktree (or live_workspace) first."
            )
        if self.environment is None:
            return []

        from axon.workspace.hunks import (
            parse_unified_diff,
            revert_hunks_in_working_file,
        )

        full_diff = self.environment.diff()
        files = [f for f in parse_unified_diff(full_diff) if f.path == file_path]
        if not files:
            raise RuntimeError(f"No pending changes for file: {file_path}")
        file_diff = files[0]
        all_indices = {h.index for h in file_diff.hunks}
        keep = set(hunk_indices)
        unknown = keep - all_indices
        if unknown:
            raise RuntimeError(
                f"Unknown hunk indices for {file_path}: {sorted(unknown)}; "
                f"available 1..{len(file_diff.hunks)}"
            )
        revert = sorted(all_indices - keep)
        working = self.environment.require_paths().working_path / file_path
        if revert:
            ok = revert_hunks_in_working_file(working, file_diff, revert)
            if not ok:
                raise RuntimeError(
                    f"Could not revert hunks {revert} in {file_path}; "
                    "working tree drifted from expected diff. Use /apply for whole-file."
                )

        # Standard apply now promotes only the kept changes.
        changed = self.environment.apply()
        self.environment.cleanup()
        self.environment = None
        self.repo_map = self.repo_builder.refresh(self.repo_map, changed)
        self.record.approval_state = (
            ApprovalState.PARTIAL if revert else ApprovalState.APPLIED
        )
        self.record.pending_change_set = PendingChangeSet(
            changed_files=[],
            diff="",
            approval_state=self.record.approval_state,
            validation_summary=self.record.pending_change_set.validation_summary,
            updated_at=datetime.utcnow(),
        )
        self.last_summary = None
        self._record_history(
            "system",
            f"Partial apply on {file_path}: kept hunks {sorted(keep)}, "
            f"reverted {revert or 'none'}.",
            kind="apply",
        )
        self._persist()
        return changed

    def set_progress_callback(self, callback: Any) -> None:
        """Register a callable(phase: str) that receives phase-change events."""
        self._progress_callback = callback

    def _emit(self, phase: str) -> None:
        if self._progress_callback is not None:
            try:
                self._progress_callback(phase)
            except Exception:  # noqa: BLE001
                pass

    def _make_tiered_client(self, model: str) -> ModelClient:
        """Factory used by TieredRouter to create alternate-tier ModelClient instances."""
        return ModelClient(
            model=model,
            api_key=self.provider_config.api_key or None,
            base_url=self.provider_config.base_url or None,
        )

    async def _run_critic(self, diff: str, prompt: str) -> CriticResult:
        """Run the adversarial CriticAgent on the proposed diff.

        Uses the CRITIQUE tier (most capable model) when budget allows.
        Falls back to a fast approval if the critic is disabled or has no diff.
        """
        if not self.config.enable_critic or not diff.strip():
            return CRITIC_FAST
        try:
            critique_client = self.tiered_router.get(OperationTier.CRITIQUE)
            agent = CriticAgent(llm=critique_client)
            context_summary = self.repo_map.summary if hasattr(self.repo_map, "summary") else ""
            result = await agent.review(task=prompt, diff=diff, context_summary=context_summary)
            self.tiered_router.record(OperationTier.CRITIQUE, 0)
            return result
        except Exception as exc:  # noqa: BLE001 — critic must never break the loop
            logger.warning("CriticAgent error (non-fatal): %s", exc)
            return CRITIC_FAST

    async def _critic_repair(
        self,
        prompt: str,
        plan_payload: dict[str, Any],
        critic_result: CriticResult,
        tooling: WorkspaceTooling,
        impact: ImpactReport,
    ) -> dict[str, Any]:
        """Produce a repair payload that addresses critic blockers."""
        current_files = self._collect_files(impact.changed_files or [], tooling)
        critic_feedback = critic_result.format_for_repair()
        prompt_text = (
            f"Task:\n{prompt}\n\n"
            f"Original plan:\n{json.dumps(plan_payload, indent=2)}\n\n"
            f"{critic_feedback}\n\n"
            f"Current files:\n{_render_file_bundle(current_files)}"
        )
        result = await self._complete(system=REPAIR_SYSTEM_PROMPT, prompt=prompt_text, max_tokens=3_000)
        return _parse_json(result.content, fallback={"summary": "critic repair", "changes": []})

    def _auto_crystallize(
        self,
        prompt: str,
        changed_files: list[str],
        validation: ValidationResult,
    ) -> None:
        """Learn patterns from a successful agent run and store as memory crystals.

        Crystals start with low confidence (0.25) and are reinforced when the
        same pattern recurs. Over time, Axon becomes measurably better at your
        specific codebase.
        """
        try:
            # File co-change pattern: these files tend to change together
            if len(changed_files) >= 2:
                pattern = f"Changes to {changed_files[0]} often require editing {', '.join(changed_files[1:3])}"
                self.memory.add_crystal(rule=pattern, scope=CrystalScope.PROJECT, confidence=0.25)

            # Validation pattern: which checks passed for this type of change
            if validation.checks:
                passed_checks = [c.name for c in validation.checks if c.status == "passed"]
                if passed_checks:
                    check_names = ", ".join(passed_checks[:4])
                    pattern = f"After changes like '{prompt[:60].strip()}', run: {check_names}"
                    self.memory.add_crystal(rule=pattern, scope=CrystalScope.PROJECT, confidence=0.2)
        except Exception:  # noqa: BLE001 — learning must never break a session
            pass

    def learning_stats(self) -> str:
        """Return a summary of what Axon has learned about this workspace."""
        try:
            crystals = self.memory.list_crystals()
            project_crystals = [c for c in crystals if getattr(c.scope, "value", "") == "project"]
            global_crystals = [c for c in crystals if getattr(c.scope, "value", "") == "global"]
            high_conf = [c for c in crystals if c.confidence >= 0.6]
            lines = [
                f"Memory: {len(crystals)} pattern(s) learned",
                f"  {len(project_crystals)} project-specific, {len(global_crystals)} global",
                f"  {len(high_conf)} high-confidence (≥0.6) — these are actively injected into prompts",
            ]
            if crystals:
                lines.append("Recent patterns:")
                for c in crystals[-3:]:
                    lines.append(f"  [{c.confidence:.0%}] {c.rule[:80]}")
            return "\n".join(lines)
        except Exception:  # noqa: BLE001
            return "Memory stats unavailable."

    def tier_stats(self) -> str:
        """Return model tier usage statistics."""
        lines = [
            f"Budget: {self.config.model_budget.value}",
            self.tiered_router.stats.summary(),
        ]
        return "\n".join(lines)

    def _recall_memory_prefix(self, task: str) -> str:
        """Select relevant crystals for the task and render them as a prompt prefix.

        Returns empty string if memory is unavailable or no crystals matched.
        """
        try:
            selection = self.memory.select_for_task(task, max_items=8)
        except Exception:  # noqa: BLE001 — recall must never break a turn
            return ""
        if not selection.crystals:
            return ""
        lines = ["Remembered guidance (apply when relevant):"]
        for crystal in selection.crystals:
            scope = getattr(getattr(crystal, "scope", None), "value", "") or ""
            scope_tag = f"[{scope}] " if scope else ""
            lines.append(f"- {scope_tag}{crystal.rule}")
        return "\n".join(lines) + "\n\n"

    def safety_review(self) -> list[dict[str, str]]:
        """Scan the pending diff for risky patterns. Returns a list of findings.

        Each finding is a dict with:
          - level: "warning" | "blocker"
          - file:  path the finding applies to (or "")
          - message: human-readable description
        """
        findings: list[dict[str, str]] = []
        diff = self.record.pending_change_set.diff or ""
        if not diff:
            return findings

        risky_path_patterns = [
            (r"(?i)(^|/)\.env(\.|$|/)", "secrets file"),
            (r"(?i)credentials?\.(json|ya?ml|toml|ini)$", "credentials file"),
            (r"(?i)\.pem$|\.key$|id_rsa(\.pub)?$", "private key file"),
            (r"(?i)secrets?/", "secrets directory"),
        ]
        secret_value_patterns = [
            (r"sk-[A-Za-z0-9]{20,}", "OpenAI-style API key"),
            (r"ghp_[A-Za-z0-9]{20,}", "GitHub personal access token"),
            (r"AKIA[0-9A-Z]{16}", "AWS access key id"),
            (r"xox[abp]-[A-Za-z0-9-]{10,}", "Slack token"),
            (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key block"),
        ]
        risky_code_patterns = [
            (r"\brm\s+-rf\b", "rm -rf in shell"),
            (r"\bDROP\s+TABLE\b", "SQL DROP TABLE"),
            (r"\bTRUNCATE\s+TABLE\b", "SQL TRUNCATE TABLE"),
            (r"\bDELETE\s+FROM\s+\w+\s*;", "unscoped SQL DELETE"),
            (r"shell=True", "shell=True (command-injection risk)"),
            (r"\beval\s*\(", "use of eval()"),
            (r"\bexec\s*\(", "use of exec()"),
        ]

        current_file = ""
        for line in diff.splitlines():
            if line.startswith("diff --git") or line.startswith("+++ b/"):
                if line.startswith("+++ b/"):
                    current_file = line[6:].strip()
                for pat, label in risky_path_patterns:
                    if re.search(pat, current_file):
                        findings.append({
                            "level": "blocker",
                            "file": current_file,
                            "message": f"diff touches a {label}: {current_file}",
                        })
                continue
            if line.startswith("+++ ") or line.startswith("--- "):
                continue
            if not line.startswith("+"):
                continue
            added = line[1:]
            for pat, label in secret_value_patterns:
                if re.search(pat, added):
                    findings.append({
                        "level": "blocker",
                        "file": current_file,
                        "message": f"likely hardcoded {label}",
                    })
            for pat, label in risky_code_patterns:
                if re.search(pat, added):
                    findings.append({
                        "level": "warning",
                        "file": current_file,
                        "message": label,
                    })
        # De-duplicate by (level, file, message).
        seen: set[tuple[str, str, str]] = set()
        unique: list[dict[str, str]] = []
        for f in findings:
            key = (f["level"], f["file"], f["message"])
            if key not in seen:
                seen.add(key)
                unique.append(f)
        return unique

    def apply(self) -> list[str]:
        if self.environment is None:
            return []
        changed = self.environment.apply()
        self.environment.cleanup()
        self.environment = None
        self.repo_map = self.repo_builder.refresh(self.repo_map, changed)
        self.record.approval_state = ApprovalState.APPLIED
        self.record.pending_change_set = PendingChangeSet(
            changed_files=[],
            diff="",
            approval_state=ApprovalState.APPLIED,
            validation_summary=self.record.pending_change_set.validation_summary,
            updated_at=datetime.utcnow(),
        )
        self.last_summary = None
        self._record_history("system", f"Applied changes: {', '.join(changed) or 'none'}", kind="apply")
        self._persist()
        return changed

    def approve(self) -> ApprovalState:
        if not self.get_changed_files():
            self.record.approval_state = ApprovalState.NONE
            self.record.pending_change_set.approval_state = ApprovalState.NONE
            self._persist()
            return self.record.approval_state
        self.record.approval_state = ApprovalState.APPROVED
        self.record.pending_change_set.approval_state = ApprovalState.APPROVED
        self.record.pending_change_set.updated_at = datetime.utcnow()
        self._record_history("system", "Approved pending changes.", kind="approval")
        self._persist()
        return self.record.approval_state

    def discard(self) -> None:
        if self.environment is not None:
            self.environment.discard()
            self.environment.cleanup()
            self.environment = None
        self.repo_map = self.repo_builder.build()
        self.record.approval_state = ApprovalState.DISCARDED
        self.record.pending_change_set = PendingChangeSet(
            changed_files=[],
            diff="",
            approval_state=ApprovalState.DISCARDED,
            validation_summary="",
            updated_at=datetime.utcnow(),
        )
        self.last_summary = None
        self._record_history("system", "Discarded pending changes.", kind="discard")
        self._persist()

    def reject(self) -> ApprovalState:
        self.discard()
        return self.record.approval_state

    def get_checks(self) -> list[ValidationCheck]:
        return list(self.record.checks)

    def get_changed_files(self) -> list[str]:
        if self.record.pending_change_set.changed_files:
            return list(self.record.pending_change_set.changed_files)
        if self.environment is None:
            return []
        return self.environment.list_changed_files()

    def show_file(self, rel_path: str) -> str:
        target_root = self.environment.require_paths().working_path if self.environment else self.config.workspace
        candidate = Path(target_root) / rel_path
        if not candidate.exists() or not candidate.is_file():
            return f"File not found: {rel_path}"
        return candidate.read_text(encoding="utf-8", errors="ignore")

    def status(self) -> str:
        changed = self.get_changed_files()
        lines = [
            f"Session: {self.session_id}",
            f"Workspace: {self.config.workspace}",
            f"Provider/Model: {self.config.provider.value} / {self.model.model}",
            f"Mode: {self.config.mode.value}",
            f"Execution: {self.config.execution_mode.value}",
            f"Approval: {self.record.approval_state.value}",
            f"Changed files: {', '.join(changed) or 'none'}",
            f"History entries: {len(self.record.history)}",
            f"Attempts: {len(self.record.attempts)}",
            f"Config: {self.config_manager.path}",
            "",
            self.tier_stats(),
            "",
            self.learning_stats(),
        ]
        return "\n".join(lines)

    def close(self) -> None:
        self._persist()
        if self.environment and self.config.auto_cleanup and self.record.approval_state in {ApprovalState.NONE, ApprovalState.DISCARDED, ApprovalState.APPLIED}:
            self.environment.cleanup()
            self.environment = None

    def record_command(self, command: str) -> None:
        self.command_history.append(command)
        self.record.command_history = list(self.command_history[-100:])
        self._persist()

    def _ensure_environment(self) -> WorkspaceExecutionEnvironment:
        if self.environment is None:
            self.environment = create_execution_environment(
                str(self.config.workspace),
                self.config.execution_mode.value,
                self.config.ignore_patterns or list(DEFAULT_IGNORE_PATTERNS),
            )
            self.environment.prepare()
        return self.environment

    async def _agent_plan(self, prompt: str, context: Any) -> dict[str, Any]:
        turn_context = self._build_turn_context()
        rendered = _render_context_prompt(prompt, context, include_contents=True)
        if turn_context:
            rendered = f"{turn_context}\n\n{rendered}"
        memory_prefix = self._recall_memory_prefix(prompt)
        if memory_prefix:
            rendered = f"{memory_prefix}{rendered}"
        result = await self._complete(
            system=AGENT_PLAN_SYSTEM_PROMPT,
            prompt=rendered,
            max_tokens=1800,
        )
        return _parse_json(result.content, fallback={
            "summary": "Single-file change plan",
            "steps": [prompt],
            "files_to_inspect": [item.path for item in context.files],
            "files_to_modify": [item.path for item in context.files[:2]],
            "commands_to_run": [],
            "acceptance_criteria": ["Code answers the prompt"],
        })

    async def _agent_edit(
        self,
        prompt: str,
        context: Any,
        plan_payload: dict[str, Any],
        extra_context: dict[str, str],
    ) -> dict[str, Any]:
        turn_context = self._build_turn_context()
        prompt_text = (
            f"{turn_context + chr(10) + chr(10) if turn_context else ''}"
            f"Task:\n{prompt}\n\n"
            f"Repo summary:\n{context.repo_summary}\n\n"
            f"Plan:\n{json.dumps(plan_payload, indent=2)}\n\n"
            f"Relevant files:\n{_render_file_bundle(extra_context)}"
        )
        result = await self._complete(
            system=AGENT_EDIT_SYSTEM_PROMPT,
            prompt=prompt_text,
            max_tokens=3_000,
        )
        return _parse_json(result.content, fallback={"summary": "", "changes": []})

    async def _repair(
        self,
        prompt: str,
        plan_payload: dict[str, Any],
        validation: ValidationResult,
        tooling: WorkspaceTooling,
        impact: ImpactReport,
    ) -> dict[str, Any]:
        current_files = self._collect_files(impact.changed_files, tooling)
        turn_context = self._build_turn_context()
        prompt_text = (
            f"{turn_context + chr(10) + chr(10) if turn_context else ''}"
            f"Task:\n{prompt}\n\n"
            f"Original plan:\n{json.dumps(plan_payload, indent=2)}\n\n"
            f"Validation failures:\n{validation.summary}\n\n"
            f"Checks:\n{json.dumps([check.model_dump() for check in validation.checks], indent=2)}\n\n"
            f"Current files:\n{_render_file_bundle(current_files)}"
        )
        result = await self._complete(
            system=REPAIR_SYSTEM_PROMPT,
            prompt=prompt_text,
            max_tokens=3_000,
        )
        return _parse_json(result.content, fallback={"summary": "", "changes": []})

    def _apply_changes(self, payload: dict[str, Any], tooling: WorkspaceTooling) -> list[str]:
        changed_paths: list[str] = []
        for change in payload.get("changes", []):
            path = str(change.get("path", "")).strip()
            action = str(change.get("action", "write")).strip().lower()
            if not path:
                continue
            changed = False
            if action == "replace_text":
                target = str(change.get("target", ""))
                replacement = str(change.get("replacement", ""))
                changed = tooling.replace_text(path, target, replacement)
                if not changed:
                    fallback_content = str(change.get("content", ""))
                    if fallback_content:
                        tooling.write_file(path, fallback_content)
                        changed = True
            elif action == "append":
                tooling.append_file(path, str(change.get("content", "")))
                changed = True
            else:
                tooling.write_file(path, str(change.get("content", "")))
                changed = True
            if changed and path not in changed_paths:
                changed_paths.append(path)
        return changed_paths

    def _collect_files(self, paths: list[str], tooling: WorkspaceTooling) -> dict[str, str]:
        bundle: dict[str, str] = {}
        for rel_path in paths:
            path = str(rel_path).strip()
            if not path:
                continue
            candidate = tooling.working_path / path
            if candidate.exists() and candidate.is_file():
                try:
                    bundle[path] = tooling.read_file(path)[:10_000]
                except Exception:
                    continue
        return bundle

    def _build_impact_report(self, changed_files: list[str], tooling: WorkspaceTooling) -> ImpactReport:
        related_files: set[str] = set()
        related_tests: set[str] = set()
        ripple_callers: dict[str, list[str]] = {}
        notes: list[str] = []
        changed_symbols: set[str] = set()

        # Build a fresh map over the working tree (post-edit state) and refresh
        # the cached self.repo_map so subsequent retrievals reflect the changes.
        working_builder = RepoMapBuilder(
            str(tooling.working_path),
            self.config.ignore_patterns or list(DEFAULT_IGNORE_PATTERNS),
        )
        repo_map = working_builder.build()
        self.repo_map = repo_map

        for rel_path in changed_files:
            candidate = tooling.working_path / rel_path
            if not candidate.exists():
                continue
            try:
                text = candidate.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            changed_symbols.update(_extract_defined_symbols(text))
            related_tests.update(repo_map.test_mapping.get(rel_path, []))

        # Transitive ripple via reverse_import_graph (BFS, depth-capped, file-capped).
        max_depth = max(1, int(self.config.max_ripple_depth or 1))
        max_files = max(1, int(self.config.max_ripple_files or 25))
        frontier: list[str] = list(changed_files)
        visited: set[str] = set(changed_files)
        depth_reached = 0
        for depth in range(1, max_depth + 1):
            next_frontier: list[str] = []
            for rel_path in frontier:
                for dependent in repo_map.reverse_import_graph.get(rel_path, []):
                    if dependent in visited or dependent in changed_files:
                        continue
                    if len(related_files) >= max_files:
                        break
                    visited.add(dependent)
                    related_files.add(dependent)
                    next_frontier.append(dependent)
                    related_tests.update(repo_map.test_mapping.get(dependent, []))
                if len(related_files) >= max_files:
                    break
            if not next_frontier:
                break
            depth_reached = depth
            frontier = next_frontier
            if len(related_files) >= max_files:
                break

        # Symbol-level callers: scan each downstream file for references to
        # newly-defined symbols and record which symbols each one calls.
        if changed_symbols and related_files:
            symbol_pattern = re.compile(
                r"\b(" + "|".join(re.escape(s) for s in sorted(changed_symbols) if s) + r")\b"
            ) if changed_symbols else None
            for rel_path in sorted(related_files):
                candidate = tooling.working_path / rel_path
                if not candidate.exists() or not candidate.is_file():
                    continue
                try:
                    text = candidate.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if symbol_pattern is None:
                    continue
                hits = sorted({m.group(1) for m in symbol_pattern.finditer(text)})
                if hits:
                    ripple_callers[rel_path] = hits

        # Augment with stem-matched test files (kept from prior heuristic).
        for repo_file in repo_map.files:
            if repo_file.path in changed_files:
                continue
            if repo_file.path.startswith("tests/") or "/tests/" in repo_file.path:
                if any(Path(item).stem.lower() in repo_file.path.lower() for item in changed_files):
                    related_tests.add(repo_file.path)

        if related_files:
            notes.append(
                f"Ripple traced to depth {depth_reached or 1} "
                f"({len(related_files)} downstream file(s); cap {max_files})."
            )
        if related_tests:
            notes.append("Targeted tests inferred from workspace test mapping and changed symbols.")
        if changed_symbols:
            notes.append(f"Tracked symbols: {', '.join(sorted(changed_symbols)[:8])}")
        if ripple_callers:
            notes.append(
                f"Symbol-level callers: {len(ripple_callers)} file(s) reference changed symbols."
            )

        return ImpactReport(
            changed_files=sorted(changed_files),
            related_files=sorted(related_files - set(changed_files)),
            related_tests=sorted(related_tests),
            ripple_callers=ripple_callers,
            ripple_depth=depth_reached,
            notes=notes,
        )

    def _build_validation_plan(
        self,
        changed_files: list[str],
        impact: ImpactReport,
        plan_payload: dict[str, Any],
    ) -> ValidationPlan:
        return self.validation_planner.build(
            changed_files=changed_files,
            impact=impact,
            repo_map=self.repo_map,
            requested_commands=[str(item) for item in plan_payload.get("commands_to_run", [])],
        )

    def _run_validation(
        self,
        plan: ValidationPlan,
        tooling: WorkspaceTooling,
    ) -> ValidationResult:
        if not plan.checks:
            return ValidationResult(summary="No validation commands were selected.")

        completed: list[ValidationCheck] = []
        risks: list[str] = []
        for check in plan.checks:
            self.record_command(check.command)
            result = tooling.run_command(check.command)
            result.name = check.name
            completed.append(result)
            if result.status == "blocked":
                self.blocked_reasons.append(result.stderr or f"Blocked command: {result.command}")
                risks.append(result.stderr or f"Blocked command: {result.command}")
            elif result.status != "passed":
                risks.append(result.stderr or result.stdout or f"Check failed: {result.command}")

        passed = all(item.status in {"passed"} for item in completed)
        summary_lines = [
            f"{item.name}: {item.status}" + (
                f" (exit={item.exit_code})" if item.exit_code is not None else ""
            )
            for item in completed
        ]
        self.record.checks = completed
        self._persist()
        return ValidationResult(
            checks=completed,
            passed=passed,
            summary="\n".join(summary_lines),
            remaining_risks=risks,
        )

    def _render_agent_summary(
        self,
        prompt: str,
        plan_payload: dict[str, Any],
        changed_files: list[str],
        impact: ImpactReport,
        validation: ValidationResult,
        diff: str,
        critic_result: CriticResult | None = None,
    ) -> str:
        lines = [
            f"[agent] {prompt}",
            f"Plan: {plan_payload.get('summary', '').strip() or 'n/a'}",
            f"Approval: {self.record.approval_state.value if changed_files else ApprovalState.NONE.value}",
            "",
            "Changed files:",
        ]
        if changed_files:
            lines.extend(f"- {path}" for path in changed_files)
        else:
            lines.append("- none")

        lines.extend(["", "Impact summary:"])
        if impact.related_files:
            ripple_header = (
                f"Ripple: {len(impact.related_files)} downstream file(s)"
                f" (depth {impact.ripple_depth or 1}),"
                f" {len(impact.related_tests)} test(s) added to validation."
            )
            lines.append(ripple_header)
            lines.extend(f"- related file: {path}" for path in impact.related_files[:12])
        else:
            lines.append("- no additional related files found")
        lines.extend(f"- related test: {path}" for path in impact.related_tests[:8])
        if impact.ripple_callers:
            lines.append("- symbol callers:")
            for path, syms in list(impact.ripple_callers.items())[:8]:
                lines.append(f"  - {path}: {', '.join(syms[:6])}")
        lines.extend(f"- note: {note}" for note in impact.notes)

        lines.extend(["", "Checks run:"])
        if validation.checks:
            lines.extend(
                f"- {check.name}: {check.status}" + (
                    f" (exit={check.exit_code})" if check.exit_code is not None else ""
                )
                for check in validation.checks
            )
        else:
            lines.append("- none")

        if self.record.attempts:
            lines.extend(["", "Attempt history:"])
            lines.extend(
                f"- #{attempt.attempt_index} {attempt.phase}: {attempt.summary}"
                for attempt in self.record.attempts
            )

        if validation.remaining_risks:
            lines.extend(["", "Blocked or remaining issues:"])
            lines.extend(f"- {risk}" for risk in validation.remaining_risks[:8])

        if critic_result is not None:
            lines.extend(["", "Critic review:"])
            lines.append(critic_result.format_for_display())

        if diff.strip():
            lines.extend(["", "Diff preview:", diff[:12_000]])
        return "\n".join(lines)

    async def _complete(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 2_400,
    ) -> CompletionResult:
        self._emit("thinking")
        model_name = getattr(self.model, "model", "")
        if model_name.startswith("ollama"):
            prompt = _cap_prompt_for_local(prompt, max_chars=6_000)
        result = await self.model.call(
            prompt=prompt,
            system=system,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        try:
            tokens = int(getattr(result, "total_tokens", 0) or 0)
            cost = float(getattr(result, "cost_usd", 0.0) or 0.0)
            self.audit_log.log_agent_action(
                task_id=self.session_id,
                sub_task_id="",
                agent="workspace_session",
                action="llm_call",
                outcome="ok",
                tokens_used=tokens,
                cost_usd=cost,
                model=getattr(self.model, "model", ""),
                max_tokens=max_tokens,
            )
        except Exception:  # noqa: BLE001 — audit must never break a turn
            pass
        return result

    def _build_turn_context(
        self,
        *,
        max_chars: int = 6_000,
        max_exchanges: int = 4,
    ) -> str:
        """Assemble prior-turn context (history + uncommitted edits) for prompts.

        Skips the most-recent user message (already injected as Task) and any
        history attached to a rejected/discarded change set.
        """
        history = list(self.record.history)
        if not history and not self.record.pending_change_set.diff:
            return ""

        # Drop the trailing user message that triggered this turn.
        if history and history[-1].role == "user":
            history = history[:-1]

        # Filter rejected/discarded approvals out of the carry-over.
        discarded_states = {ApprovalState.DISCARDED, ApprovalState.PARTIAL}
        if self.record.pending_change_set.approval_state in discarded_states:
            # Don't surface a rejected diff as if it's still in flight.
            pending_diff = ""
        else:
            pending_diff = self.record.pending_change_set.diff or ""

        # Take the last few user/assistant exchanges (skip system entries).
        speaker_entries = [
            entry for entry in history if entry.role in {"user", "assistant"}
        ]
        tail = speaker_entries[-(max_exchanges * 2):]
        if not tail and not pending_diff:
            return ""

        lines: list[str] = ["## Prior conversation"]
        budget = max_chars
        for entry in tail:
            label = "User" if entry.role == "user" else "Assistant"
            body = (entry.content or "").strip()
            if not body:
                continue
            snippet = body[: max(200, budget // max(1, len(tail)))]
            block = f"\n{label}:\n{snippet}"
            if len(block) > budget:
                block = block[: budget]
            lines.append(block)
            budget -= len(block)
            if budget <= 0:
                break

        if pending_diff:
            lines.append("\n## Uncommitted edits from prior turn (not yet approved)")
            lines.append("```diff")
            lines.append(pending_diff[:4_000])
            lines.append("```")

        return "\n".join(lines)

    def _record_history(self, role: str, content: str, *, kind: str = "message") -> None:
        self.record.history.append(SessionHistoryEntry(role=role, content=content, kind=kind))
        self.record.history = self.record.history[-200:]
        self._persist()

    def _record_attempt(
        self,
        phase: str,
        summary: str,
        *,
        files_considered: list[str] | None = None,
        files_changed: list[str] | None = None,
        validation_summary: str = "",
        blocked_reasons: list[str] | None = None,
    ) -> None:
        self.record.attempts.append(
            ExecutionAttempt(
                attempt_index=len(self.record.attempts) + 1,
                phase=phase,
                summary=summary,
                files_considered=files_considered or [],
                files_changed=files_changed or [],
                validation_summary=validation_summary,
                blocked_reasons=blocked_reasons or [],
            )
        )
        self.record.attempts = self.record.attempts[-20:]
        self._persist()

    def _finalize_summary(
        self,
        summary: AgentRunSummary,
        *,
        assistant_output: str,
        checks: list[ValidationCheck] | None = None,
    ) -> None:
        self.last_summary = summary
        self.record.last_summary = summary
        if checks is not None:
            self.record.checks = list(checks)
        self.record.mode = summary.mode
        self.record.provider = self.config.provider
        self.record.model = self.model.model
        self.record.execution_mode = self.config.execution_mode
        self._record_history("assistant", assistant_output)
        self._persist()

    def _persist(self) -> None:
        self.record.updated_at = datetime.utcnow()
        self.session_store.save(self.record)

    @staticmethod
    def _classify_validation_failure(validation: ValidationResult) -> str:
        if any(check.status == "blocked" for check in validation.checks):
            return "blocked command"
        combined = "\n".join(
            f"{check.stdout}\n{check.stderr}" for check in validation.checks
        ).lower()
        if "syntaxerror" in combined or "indentationerror" in combined:
            return "syntax failure"
        if "module not found" in combined or "no module named" in combined:
            return "missing dependency or tool"
        if "failed" in combined or "assert" in combined:
            return "test failure"
        return "validation failure"


def _cap_prompt_for_local(prompt: str, max_chars: int) -> str:
    """Truncate a prompt for local/Ollama models to avoid context-window overload.

    Keeps the first `max_chars` characters and appends a notice so the model
    knows the context was trimmed rather than seeing a silent mid-sentence cut.
    """
    if len(prompt) <= max_chars:
        return prompt
    return prompt[:max_chars] + "\n\n[...context truncated to fit local model context window...]"


def _render_context_prompt(prompt: str, context: Any, *, include_contents: bool) -> str:
    lines = [
        f"User task:\n{prompt}",
        "",
        f"Repo summary:\n{context.repo_summary}",
        "",
    ]
    if context.files:
        lines.append("Relevant files:")
        for item in context.files:
            lines.append(f"- {item.path} ({item.reason}, score={item.score:.1f})")
        if include_contents:
            for item in context.files:
                lines.extend([
                    "",
                    f"FILE: {item.path}",
                    "```",
                    item.content,
                    "```",
                ])
    return "\n".join(lines)


def _render_file_bundle(files: dict[str, str]) -> str:
    if not files:
        return "No file contents available."
    parts: list[str] = []
    for path, content in files.items():
        parts.extend([f"FILE: {path}", "```", content, "```", ""])
    return "\n".join(parts).strip()


def _parse_json(content: str, fallback: dict[str, Any]) -> dict[str, Any]:
    raw = content.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass
    return fallback


def _resolve_model_name(provider: ProviderProfile, model: str) -> str:
    normalized = model.strip()
    if not normalized and provider == ProviderProfile.OLLAMA:
        discovered = detect_ollama_models()
        if discovered:
            normalized = discovered[0]
    if not normalized:
        fallback_models = {
            ProviderProfile.OLLAMA: "llama3.1:8b",
            ProviderProfile.OPENAI: "gpt-4o-mini",
            ProviderProfile.ANTHROPIC: "claude-3-5-sonnet-latest",
            ProviderProfile.GROQ: "groq/llama-3.3-70b-versatile",
            ProviderProfile.OPENROUTER: "openrouter/openai/gpt-4o-mini",
        }
        normalized = fallback_models[provider]
    if provider == ProviderProfile.OLLAMA and not normalized.startswith("ollama/"):
        return f"ollama/{normalized}"
    return normalized


def _build_resolution_note(
    *,
    provider: ProviderProfile,
    requested_model: str,
    resolved_model: str,
    config_path: Path,
) -> str:
    requested = (requested_model or "").strip()
    if provider == ProviderProfile.OLLAMA:
        display_resolved = resolved_model.split("/", 1)[1] if resolved_model.startswith("ollama/") else resolved_model
        if requested and requested != display_resolved and requested != resolved_model:
            return (
                f"Resolved Ollama model to {display_resolved} because the requested model "
                f"was not available locally. Config: {config_path}"
            )
        if not requested:
            return f"Using detected Ollama model {display_resolved}. Config: {config_path}"
    if requested and requested != resolved_model:
        return f"Resolved model to {resolved_model}. Config: {config_path}"
    return f"Using {provider.value} / {resolved_model}. Config: {config_path}"


def _extract_defined_symbols(text: str) -> set[str]:
    matches = re.findall(r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.MULTILINE)
    return set(matches)
