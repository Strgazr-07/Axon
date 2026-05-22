"""Shared memory/crystal domain models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid


class CrystalScope(str, Enum):
    GLOBAL = "global"
    LANGUAGE = "language"
    TEAM = "team"
    PROJECT = "project"
    API = "api"
    ENVIRONMENT = "environment"
    TASK_TYPE = "task_type"


class CrystalStatus(str, Enum):
    ACTIVE = "active"
    FLAGGED_FOR_REVIEW = "flagged_for_review"
    ARCHIVED = "archived"
    DEMOTED = "demoted"
    SUPERSEDED = "superseded"
    CANDIDATE = "candidate"


class MemoryTier(str, Enum):
    RAW = "raw"
    SUMMARY = "summary"
    ABSTRACTION = "abstraction"
    CRYSTAL = "crystal"


@dataclass
class Crystal:
    """Versioned durable memory atom."""

    id: str
    rule: str
    scope: CrystalScope
    version: int = 1
    supersedes: str | None = None
    status: CrystalStatus = CrystalStatus.ACTIVE
    tier: MemoryTier = MemoryTier.CRYSTAL
    confidence: float = 0.5
    confirmed_count: int = 0
    contradiction_count: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_confirmed_at: datetime = field(default_factory=datetime.utcnow)
    demoted_at: datetime | None = None
    superseded_at: datetime | None = None
    ttl_days: int | None = None
    metadata: dict = field(default_factory=dict)

    @classmethod
    def new(
        cls,
        rule: str,
        scope: CrystalScope,
        *,
        confidence: float = 0.5,
        metadata: dict | None = None,
    ) -> "Crystal":
        return cls(
            id=f"crystal-{uuid.uuid4().hex[:12]}",
            rule=rule,
            scope=scope,
            confidence=confidence,
            metadata=metadata or {},
        )


@dataclass
class AgentFailure:
    """Compact failure signal from execution layer."""

    task_id: str
    sub_task_id: str
    error_message: str
    last_action: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ContradictionEvent:
    """Detected contradiction between failure and active crystal guidance."""

    crystal_id: str
    task_id: str
    sub_task_id: str
    score: float
    reason: str
    demoted: bool = False


@dataclass
class ShadowTestTask:
    """Task with known expected behavior for candidate validation."""

    id: str
    prompt: str
    expected_score: float = 1.0
    metadata: dict = field(default_factory=dict)


@dataclass
class ShadowRunResult:
    """Outcome of one shadow run."""

    score: float
    passed: bool
    details: dict = field(default_factory=dict)


@dataclass
class ShadowValidationResult:
    """Promotion decision from shadow validation."""

    approved: bool
    improvement_score: float
    recommendation: str
    baseline: ShadowRunResult
    with_candidate: ShadowRunResult
