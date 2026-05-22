"""
axon Event Bus — real-time pub/sub for dashboard streaming.

Every component (orchestrator, accuracy engine, cost tracker, audit log)
emits events here. The FastAPI server subscribes and forwards them to
WebSocket clients so the dashboard updates live.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Awaitable, Callable


class EventType(str, Enum):
    # Task lifecycle
    TASK_STARTED     = "task.started"
    TASK_COMPLETED   = "task.completed"
    TASK_FAILED      = "task.failed"

    # Orchestration
    PLAN_CREATED     = "plan.created"
    BATCH_STARTED    = "batch.started"
    BATCH_COMPLETED  = "batch.completed"

    # Agent activity
    AGENT_STARTED    = "agent.started"
    AGENT_COMPLETED  = "agent.completed"
    AGENT_FAILED     = "agent.failed"

    # Accuracy engine
    ACCURACY_LAYER   = "accuracy.layer"

    # Observability
    COST_UPDATE      = "cost.update"
    AUDIT_EVENT      = "audit.event"

    # Memory
    CRYSTAL_FORMED   = "memory.crystal"

    # Safety
    SAFETY_CHECK     = "safety.check"

    # System
    SYSTEM_STATUS    = "system.status"


@dataclass
class MeshEvent:
    """A single real-time event emitted by any component."""
    type: EventType
    task_id: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    event_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "task_id": self.task_id,
            "data": self.data,
            "timestamp": self.timestamp,
            "event_id": self.event_id,
        }


AsyncHandler = Callable[[MeshEvent], Awaitable[None]]


class EventBus:
    """
    Async pub/sub event bus.

    Components call emit() / emit_nowait() to broadcast events.
    The server subscribes via subscribe() to forward them to WebSocket clients.
    """

    def __init__(self, max_history: int = 500) -> None:
        self._subscribers: list[AsyncHandler] = []
        self._history: list[MeshEvent] = []
        self._max_history = max_history

    # ── Subscription ─────────────────────────────────────────────────────────

    def subscribe(self, handler: AsyncHandler) -> None:
        """Register an async callback to receive all future events."""
        self._subscribers.append(handler)

    def unsubscribe(self, handler: AsyncHandler) -> None:
        self._subscribers = [h for h in self._subscribers if h is not handler]

    # ── Emission ──────────────────────────────────────────────────────────────

    async def emit(self, event: MeshEvent) -> None:
        """Emit event and await all subscriber callbacks."""
        self._store(event)
        if self._subscribers:
            await asyncio.gather(
                *(h(event) for h in self._subscribers),
                return_exceptions=True,
            )

    def emit_nowait(self, event: MeshEvent) -> None:
        """
        Fire-and-forget from synchronous code.
        Schedules async subscribers on the running loop if one exists.
        """
        self._store(event)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # no event loop running — skip async delivery
        for h in self._subscribers:
            loop.create_task(h(event))

    # ── History ───────────────────────────────────────────────────────────────

    def get_history(
        self,
        task_id: str | None = None,
        event_type: EventType | None = None,
        limit: int = 200,
    ) -> list[MeshEvent]:
        """Return recent events, optionally filtered."""
        events = self._history
        if task_id:
            events = [e for e in events if e.task_id == task_id]
        if event_type:
            events = [e for e in events if e.type == event_type]
        return events[-limit:]

    def clear(self) -> None:
        self._history.clear()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _store(self, event: MeshEvent) -> None:
        self._history.append(event)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]


# ── Global singleton ──────────────────────────────────────────────────────────

_bus: EventBus | None = None


def get_event_bus() -> EventBus:
    """Return the process-wide EventBus instance (created on first call)."""
    global _bus
    if _bus is None:
        _bus = EventBus()
    return _bus


def reset_event_bus() -> EventBus:
    """Replace the global bus (useful in tests)."""
    global _bus
    _bus = EventBus()
    return _bus
