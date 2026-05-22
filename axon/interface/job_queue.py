"""Async job queue for background task execution."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from axon.interface.streaming import StreamingEventEmitter
from axon.interface.webhook import WebhookDispatcher


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    """Queued task unit."""

    id: str
    task: str
    webhook_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    status: JobStatus = JobStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result: Any = None
    error: str = ""


@dataclass
class JobSubmission:
    """Submission response payload."""

    job_id: str
    status_url: str
    stream_url: str
    estimated_completion: float


class AsyncJobQueue:
    """
    Submit tasks, execute with worker coroutine, and track status.

    Worker callable signature:
      async def worker(task: str) -> Any
    """

    def __init__(
        self,
        worker,
        *,
        emitter: StreamingEventEmitter | None = None,
        webhook_dispatcher: WebhookDispatcher | None = None,
    ) -> None:
        self.worker = worker
        self.emitter = emitter or StreamingEventEmitter()
        self.webhook_dispatcher = webhook_dispatcher or WebhookDispatcher()
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._jobs: dict[str, Job] = {}
        self._loop_task: asyncio.Task | None = None
        self._shutdown = False

    async def start(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._run_loop())

    async def submit(self, task: str, webhook_url: str | None = None, metadata: dict | None = None) -> JobSubmission:
        if self._shutdown:
            raise RuntimeError("Job queue is shut down.")
        if self._loop_task is None or self._loop_task.done():
            await self.start()

        job_id = f"job-{uuid.uuid4().hex[:10]}"
        job = Job(id=job_id, task=task, webhook_url=webhook_url, metadata=metadata or {})
        self._jobs[job_id] = job
        await self._queue.put(job_id)
        await self.emitter.emit(job_id, "queued", {"task": task})
        return JobSubmission(
            job_id=job_id,
            status_url=f"/jobs/{job_id}/status",
            stream_url=f"/jobs/{job_id}/stream",
            estimated_completion=self.estimate_completion_time(task),
        )

    def get_status(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    async def wait(self, job_id: str, timeout: float | None = None) -> Job:
        started = datetime.utcnow()
        while True:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Unknown job: {job_id}")
            if job.status in {JobStatus.COMPLETED, JobStatus.FAILED}:
                return job
            if timeout is not None:
                elapsed = (datetime.utcnow() - started).total_seconds()
                if elapsed > timeout:
                    raise TimeoutError(f"Timed out waiting for job {job_id}.")
            await asyncio.sleep(0.2)

    async def shutdown(self) -> None:
        self._shutdown = True
        if self._loop_task:
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
        self._loop_task = None

    async def _run_loop(self) -> None:
        while not self._shutdown:
            job_id = await self._queue.get()
            job = self._jobs.get(job_id)
            if job is None:
                continue

            job.status = JobStatus.RUNNING
            job.started_at = datetime.utcnow()
            await self.emitter.emit(job_id, "started", {"task": job.task})

            try:
                result = await self.worker(job.task)
                job.status = JobStatus.COMPLETED
                job.result = result
                await self.emitter.emit(job_id, "completed", {"result": _to_jsonable(result)})
            except Exception as exc:
                job.status = JobStatus.FAILED
                job.error = str(exc)
                await self.emitter.emit(job_id, "failed", {"error": job.error})
            finally:
                job.completed_at = datetime.utcnow()
                await self.emitter.close(job_id)
                if job.webhook_url:
                    await self._notify_webhook(job)

    async def _notify_webhook(self, job: Job) -> None:
        payload = {
            "job_id": job.id,
            "status": job.status.value,
            "result": _to_jsonable(job.result),
            "error": job.error,
        }
        await self.webhook_dispatcher.send_json(job.webhook_url or "", payload)

    @staticmethod
    def estimate_completion_time(task: str) -> float:
        length = len(task.strip())
        if length < 120:
            return 10.0
        if length < 400:
            return 35.0
        return 90.0


def _to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool, list, dict)):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return str(value)
