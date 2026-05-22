"""
Audit Log — append-only JSONL audit trail.

Every decision, cost, accuracy layer activation, cache hit,
crystal formation, context fill level, and agent action is logged.
Black box behavior is never acceptable.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class AuditEvent:
    """A single audit event."""
    event_id: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    task_id: str = ""
    sub_task_id: str = ""
    agent: str = ""
    action: str = ""
    tool: str = ""
    target: str = ""
    risk_level: str = ""
    human_approved: bool | None = None
    outcome: str = ""
    tokens_used: int = 0
    cost_usd: float = 0.0
    accuracy_layers_triggered: list[str] = field(default_factory=list)
    rollback_snapshot_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class AuditLog:
    """
    Append-only JSONL audit log.

    Never modified, only appended. Provides full traceability
    for every action in the system.
    """

    def __init__(self, path: str = "axon_audit.jsonl") -> None:
        self.path = path
        self._events: list[AuditEvent] = []
        self._event_count = 0

    def append(self, event: AuditEvent) -> None:
        """Append an audit event to the log."""
        self._event_count += 1
        if not event.event_id:
            event.event_id = f"evt-{self._event_count:06d}"

        self._events.append(event)

        # Write to file
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(event), default=str) + "\n")
        except OSError as e:
            logger.warning(f"Could not write audit event to file: {e}")

    def log_agent_action(
        self,
        task_id: str,
        sub_task_id: str,
        agent: str,
        action: str,
        outcome: str,
        tokens_used: int = 0,
        cost_usd: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Convenience method for logging agent actions."""
        self.append(AuditEvent(
            task_id=task_id,
            sub_task_id=sub_task_id,
            agent=agent,
            action=action,
            outcome=outcome,
            tokens_used=tokens_used,
            cost_usd=cost_usd,
            metadata=kwargs,
        ))

    def get_events(
        self,
        task_id: str | None = None,
        agent: str | None = None,
    ) -> list[AuditEvent]:
        """Query events with optional filters."""
        events = self._events
        if task_id:
            events = [e for e in events if e.task_id == task_id]
        if agent:
            events = [e for e in events if e.agent == agent]
        return events

    @property
    def total_events(self) -> int:
        return self._event_count
