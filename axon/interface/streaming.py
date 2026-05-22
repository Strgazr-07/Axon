"""Progressive streaming event emitter."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class StreamEvent:
    """Single event emitted during job/task execution."""

    job_id: str
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    sequence: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)


class StreamingEventEmitter:
    """Async pub/sub emitter keyed by job id."""

    def __init__(self) -> None:
        self._queues: dict[str, list[asyncio.Queue[StreamEvent]]] = {}
        self._sequence: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def subscribe(self, job_id: str) -> asyncio.Queue[StreamEvent]:
        queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
        async with self._lock:
            self._queues.setdefault(job_id, []).append(queue)
        return queue

    async def unsubscribe(self, job_id: str, queue: asyncio.Queue[StreamEvent]) -> None:
        async with self._lock:
            queues = self._queues.get(job_id, [])
            if queue in queues:
                queues.remove(queue)
            if not queues:
                self._queues.pop(job_id, None)
                self._sequence.pop(job_id, None)

    async def emit(self, job_id: str, event_type: str, payload: dict[str, Any] | None = None) -> None:
        async with self._lock:
            seq = self._sequence.get(job_id, 0) + 1
            self._sequence[job_id] = seq
            event = StreamEvent(
                job_id=job_id,
                event_type=event_type,
                payload=payload or {},
                sequence=seq,
            )
            targets = list(self._queues.get(job_id, []))

        for queue in targets:
            await queue.put(event)

    async def close(self, job_id: str) -> None:
        async with self._lock:
            targets = self._queues.pop(job_id, [])
            self._sequence.pop(job_id, None)
        close_event = StreamEvent(job_id=job_id, event_type="stream_closed", sequence=-1)
        for queue in targets:
            await queue.put(close_event)
