"""
Agent brief and task decomposition schemas.

All data types for task decomposition, sub-task definitions,
dependency graphs, and agent input/output contracts.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum, auto
from typing import Any

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────────


class AgentType(str, Enum):
    """All specialist agent types in the axon pool."""
    CODER = "coder"
    RESEARCHER = "researcher"
    FILE_MANAGER = "file_manager"
    VALIDATOR = "validator"
    BROWSER = "browser"
    SHELL = "shell"
    DATA = "data"
    CHALLENGER = "challenger"
    JUDGE = "judge"


class Priority(str, Enum):
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


class RiskLevel(str, Enum):
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"
    IRREVERSIBLE = "irreversible"


class AccuracyProfile(str, Enum):
    """Which accuracy layers to apply."""
    FAST = "fast"           # L1 + L2 only
    STANDARD = "standard"   # L1 + L2 + L3
    HIGH = "high"           # L1 + L2 + L3 + L4
    MAXIMUM = "maximum"     # All 5 layers


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ESCALATED = "escalated"
    RETRYING = "retrying"


class OutputType(str, Enum):
    CODE = "code"
    FILE_WRITE = "file_write"
    SHELL_COMMAND = "shell_command"
    API_CALL = "api_call"
    DATA_TRANSFORM = "data_transform"
    COMPARISON = "comparison"
    RESEARCH = "research"
    REASONING = "reasoning"


# ── Sub-Task & Dependency Graph ──────────────────────────────────────────────


class SubTask(BaseModel):
    """A single node in the task dependency graph."""
    id: str = Field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    description: str
    assigned_agent: AgentType
    depends_on: list[str] = Field(default_factory=list)
    parallel_with: list[str] = Field(default_factory=list)
    deadline_tokens: int = 4000
    expected_output_schema: dict[str, Any] = Field(default_factory=dict)
    rollback_snapshot_id: str = ""
    priority: Priority = Priority.NORMAL
    risk_level: RiskLevel = RiskLevel.READ
    status: TaskStatus = TaskStatus.PENDING
    accuracy_profile: AccuracyProfile = AccuracyProfile.STANDARD
    requires_executable_grounding: bool = False


class DependencyGraph(BaseModel):
    """DAG of sub-tasks with execution ordering."""
    task_id: str = Field(default_factory=lambda: f"graph-{uuid.uuid4().hex[:8]}")
    original_task: str
    nodes: dict[str, SubTask] = Field(default_factory=dict)
    execution_order: list[list[str]] = Field(default_factory=list)
    estimated_total_cost: float = 0.0
    estimated_wall_time: float = 0.0

    def get_batch(self, batch_index: int) -> list[SubTask]:
        """Get all sub-tasks in a specific execution batch."""
        if batch_index >= len(self.execution_order):
            return []
        return [self.nodes[tid] for tid in self.execution_order[batch_index]]

    def get_initially_ready(self) -> list[SubTask]:
        """Get all tasks with no dependencies (batch 0)."""
        return self.get_batch(0)

    def mark_complete(self, task_id: str) -> None:
        """Mark a sub-task as completed."""
        if task_id in self.nodes:
            self.nodes[task_id].status = TaskStatus.COMPLETED

    def get_all_agents_needed(self) -> list[tuple[AgentType, int]]:
        """Return (agent_type, batch_index) for all agents needed."""
        result = []
        for batch_idx, batch in enumerate(self.execution_order):
            for task_id in batch:
                node = self.nodes[task_id]
                result.append((node.assigned_agent, batch_idx))
        return result


# ── Agent Brief ──────────────────────────────────────────────────────────────


class ZoneAContent(BaseModel):
    """Frozen zone content — system prompt + crystals + task description."""
    system_prompt: str = ""
    crystals: list[str] = Field(default_factory=list)
    task_description: str = ""


class ContextChunk(BaseModel):
    """A single chunk of context with scoring metadata."""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    content: str
    token_count: int = 0
    relevance_score: float = 0.5
    recency_score: float = 0.5
    importance_score: float = 0.5
    source: str = ""
    created_at: datetime = Field(default_factory=datetime.now)

    @property
    def composite_score(self) -> float:
        """Score = 0.5 * relevance + 0.3 * recency + 0.2 * importance."""
        return (0.5 * self.relevance_score +
                0.3 * self.recency_score +
                0.2 * self.importance_score)


class AgentBrief(BaseModel):
    """Structured brief sent from Master to a specialist agent."""
    # Identity
    task_id: str
    sub_task_id: str
    agent_type: AgentType

    # Instructions
    instructions: str
    expected_output_schema: dict[str, Any] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)

    # Context (pre-built by Master, zone-aware)
    zone_a: ZoneAContent = Field(default_factory=ZoneAContent)
    zone_b: list[ContextChunk] = Field(default_factory=list)

    # Budget & Safety
    deadline_tokens: int = 4000
    allowed_tools: list[str] = Field(default_factory=list)
    risk_budget: RiskLevel = RiskLevel.READ
    rollback_snapshot_id: str = ""

    # Accuracy
    accuracy_profile: AccuracyProfile = AccuracyProfile.STANDARD
    requires_executable_grounding: bool = False


# ── Agent Result ─────────────────────────────────────────────────────────────


class AgentResult(BaseModel):
    """Output produced by a specialist agent."""
    task_id: str
    sub_task_id: str
    agent_type: AgentType
    status: TaskStatus = TaskStatus.COMPLETED

    # Output
    output: str = ""
    output_type: OutputType = OutputType.REASONING
    structured_output: dict[str, Any] = Field(default_factory=dict)
    files_modified: list[str] = Field(default_factory=list)

    # Metadata
    tokens_used: int = 0         # total (input + output) for backward compat
    input_tokens: int = 0        # prompt tokens (v0.5)
    output_tokens: int = 0       # completion tokens (v0.5)
    cost_usd: float = 0.0
    wall_time_ms: float = 0.0
    accuracy_layers_triggered: list[str] = Field(default_factory=list)

    # Error info (if failed)
    error_message: str = ""
    error_trace: str = ""

    # Reasoning trace (from Forced CoT)
    reasoning_trace: dict[str, str] = Field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status == TaskStatus.COMPLETED
