"""Workspace session domain models."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field


class SessionMode(str, Enum):
    ASK = "ask"
    PLAN = "plan"
    AGENT = "agent"


class ExecutionMode(str, Enum):
    GIT_WORKTREE = "git_worktree"
    LIVE_WORKSPACE = "live_workspace"
    SANDBOX_COPY = "sandbox_copy"


class ProviderProfile(str, Enum):
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GROQ = "groq"
    OPENROUTER = "openrouter"


class ApprovalState(str, Enum):
    NONE = "none"
    PENDING = "pending"
    APPROVED = "approved"
    APPLIED = "applied"
    PARTIAL = "partial"
    DISCARDED = "discarded"


class AccuracyLevel(str, Enum):
    FAST = "fast"
    STANDARD = "standard"
    THOROUGH = "thorough"


class ModelBudget(str, Enum):
    """Controls how Axon allocates model capacity across operations.

    balanced (default): cheap model for research, standard model for editing,
    best model for adversarial critique — maximizes quality per dollar.
    economy: cheapest model for everything.
    performance: best available model for everything.
    """
    ECONOMY = "economy"
    BALANCED = "balanced"
    PERFORMANCE = "performance"


class WorkspaceSessionConfig(BaseModel):
    workspace_path: str
    provider: ProviderProfile = ProviderProfile.OLLAMA
    model: str = ""
    mode: SessionMode = SessionMode.ASK
    execution_mode: ExecutionMode = ExecutionMode.GIT_WORKTREE
    allow_web: bool = False
    auto_cleanup: bool = True
    max_retries: int = 2
    max_context_files: int = 6
    max_ripple_depth: int = 2
    max_ripple_files: int = 25
    accuracy_level: AccuracyLevel = AccuracyLevel.FAST
    model_budget: ModelBudget = ModelBudget.BALANCED
    enable_critic: bool = True
    ignore_patterns: list[str] = Field(default_factory=list)

    @property
    def workspace(self) -> Path:
        return Path(self.workspace_path).resolve()


class RetrievedFile(BaseModel):
    path: str
    score: float
    reason: str = ""
    excerpt: str = ""
    content: str = ""


class RetrievedContext(BaseModel):
    query: str
    files: list[RetrievedFile] = Field(default_factory=list)
    repo_summary: str = ""
    omitted_count: int = 0


class ImpactReport(BaseModel):
    changed_files: list[str] = Field(default_factory=list)
    related_files: list[str] = Field(default_factory=list)
    related_tests: list[str] = Field(default_factory=list)
    ripple_callers: dict[str, list[str]] = Field(default_factory=dict)
    ripple_depth: int = 0
    notes: list[str] = Field(default_factory=list)


class ValidationCheck(BaseModel):
    name: str
    command: str
    status: str = "pending"
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""


class ValidationPlan(BaseModel):
    checks: list[ValidationCheck] = Field(default_factory=list)


class ValidationResult(BaseModel):
    checks: list[ValidationCheck] = Field(default_factory=list)
    passed: bool = True
    summary: str = ""
    remaining_risks: list[str] = Field(default_factory=list)


class ExecutionAttempt(BaseModel):
    attempt_index: int
    phase: str
    summary: str = ""
    files_considered: list[str] = Field(default_factory=list)
    files_changed: list[str] = Field(default_factory=list)
    validation_summary: str = ""
    blocked_reasons: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SessionHistoryEntry(BaseModel):
    role: str
    content: str
    kind: str = "message"
    created_at: datetime = Field(default_factory=datetime.utcnow)


class PendingChangeSet(BaseModel):
    changed_files: list[str] = Field(default_factory=list)
    diff: str = ""
    approval_state: ApprovalState = ApprovalState.NONE
    validation_summary: str = ""
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class AgentRunSummary(BaseModel):
    session_id: str
    mode: SessionMode
    output: str
    changed_files: list[str] = Field(default_factory=list)
    diff: str = ""
    impact_report: ImpactReport = Field(default_factory=ImpactReport)
    validation_result: ValidationResult = Field(default_factory=ValidationResult)
    requires_apply: bool = False
    working_path: str = ""
    plan_summary: str = ""
    blocked_reasons: list[str] = Field(default_factory=list)
    execution_mode: ExecutionMode = ExecutionMode.GIT_WORKTREE
    approval_state: ApprovalState = ApprovalState.NONE
    attempts: list[ExecutionAttempt] = Field(default_factory=list)
    history: list[SessionHistoryEntry] = Field(default_factory=list)
    command_history: list[str] = Field(default_factory=list)
    # Critic agent output (populated in agent mode when enable_critic=True)
    critic_verdict: str = ""       # "approve" | "revise" | "reject" | ""
    critic_summary: str = ""       # human-readable critique summary
    critic_issues: list[dict] = Field(default_factory=list)  # serialized CriticIssues


class SessionRecord(BaseModel):
    session_id: str
    workspace_path: str
    provider: ProviderProfile
    model: str
    mode: SessionMode
    execution_mode: ExecutionMode
    approval_state: ApprovalState = ApprovalState.NONE
    pending_change_set: PendingChangeSet = Field(default_factory=PendingChangeSet)
    last_summary: AgentRunSummary | None = None
    attempts: list[ExecutionAttempt] = Field(default_factory=list)
    history: list[SessionHistoryEntry] = Field(default_factory=list)
    command_history: list[str] = Field(default_factory=list)
    checks: list[ValidationCheck] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
