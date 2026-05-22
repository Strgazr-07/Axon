"""
axon Server — FastAPI backend for the live dashboard.

Exposes:
  GET  /                       → Dashboard HTML
  POST /api/tasks              → Submit a task (runs in background)
  GET  /api/tasks              → List all tasks
  GET  /api/tasks/{id}         → Get task detail
  GET  /api/costs              → Global cost summary
  GET  /api/events             → Recent event history
  GET  /api/health             → Server health
  WS   /ws                     → Real-time event stream (WebSocket)
  POST /v1/chat/completions    → OpenAI-compatible endpoint

Start with:
    python -m axon serve
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from axon.events import EventBus, EventType, MeshEvent, get_event_bus

logger = logging.getLogger(__name__)

# ── Pydantic request models ───────────────────────────────────────────────────

class TaskRequest(BaseModel):
    task: str
    model: str = "groq/llama-3.3-70b-versatile"
    accuracy: str = "FAST"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "axon"
    messages: list[ChatMessage]
    stream: bool = False


# ── Internal task record ──────────────────────────────────────────────────────

@dataclass
class TaskRecord:
    task_id: str
    task: str
    model: str = ""
    accuracy: str = "FAST"
    status: str = "pending"
    output: str = ""
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    wall_time_ms: float = 0.0
    batches_executed: int = 0
    agents_used: int = 0
    accuracy_layers: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    agent_results: list[dict] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── App factory ───────────────────────────────────────────────────────────────

def create_app(default_model: str | None = None) -> FastAPI:
    """
    Create and configure the FastAPI application.

    Args:
        default_model: Override the default LLM model (env var axon_MODEL also works).
    """
    app = FastAPI(
        title="axon",
        version="0.5.0",
        description="Agent orchestration runtime — small model + smart process > large model + naive calls",
    )

    _model = default_model or os.getenv("axon_MODEL", "groq/llama-3.3-70b-versatile")
    _tasks: dict[str, TaskRecord] = {}
    _mesh_cache: dict[str, Any] = {}   # model → axon instance
    _ws_clients: list[WebSocket] = []
    _bus: EventBus = get_event_bus()

    # ── WebSocket broadcast ───────────────────────────────────────────────────

    async def _broadcast(event: MeshEvent) -> None:
        dead: list[WebSocket] = []
        msg = event.to_dict()
        for ws in _ws_clients:
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            try:
                _ws_clients.remove(ws)
            except ValueError:
                pass

    _bus.subscribe(_broadcast)

    # ── Lazy axon factory ───────────────────────────────────────────────

    def _get_mesh(model: str) -> Any:
        if model not in _mesh_cache:
            from axon.mesh import axon
            _mesh_cache[model] = axon(model=model)
        return _mesh_cache[model]

    # ── Dashboard ─────────────────────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        html_path = Path(__file__).parent / "dashboard" / "index.html"
        if html_path.exists():
            return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>axon — dashboard not built yet</h1>", status_code=200)

    # ── Health ────────────────────────────────────────────────────────────────

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "version": "0.5.0",
            "default_model": _model,
            "tasks_total": len(_tasks),
            "tasks_running": sum(1 for t in _tasks.values() if t.status == "running"),
            "ws_clients": len(_ws_clients),
            "loaded_models": list(_mesh_cache.keys()),
        }

    # ── Task endpoints ────────────────────────────────────────────────────────

    @app.post("/api/tasks", status_code=202)
    async def submit_task(req: TaskRequest, background_tasks: BackgroundTasks) -> dict:
        task_id = str(uuid.uuid4())[:8]
        record = TaskRecord(
            task_id=task_id,
            task=req.task,
            model=req.model or _model,
            accuracy=req.accuracy,
            status="running",
        )
        _tasks[task_id] = record

        await _bus.emit(MeshEvent(
            type=EventType.TASK_STARTED,
            task_id=task_id,
            data={"task": req.task, "model": record.model, "accuracy": req.accuracy},
        ))

        background_tasks.add_task(_run_task, task_id, req, record, _tasks, _bus, _get_mesh)
        return {"task_id": task_id, "status": "running"}

    @app.get("/api/tasks")
    async def list_tasks() -> list[dict]:
        return [r.to_dict() for r in reversed(list(_tasks.values()))]

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str) -> dict:
        record = _tasks.get(task_id)
        if not record:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
        return record.to_dict()

    # ── Cost summary ──────────────────────────────────────────────────────────

    @app.get("/api/costs")
    async def get_costs() -> dict:
        tasks = list(_tasks.values())
        return {
            "total_cost_usd": round(sum(t.total_cost_usd for t in tasks), 8),
            "total_tokens": sum(t.total_tokens for t in tasks),
            "tasks_completed": sum(1 for t in tasks if t.status == "completed"),
            "tasks_failed": sum(1 for t in tasks if t.status == "failed"),
            "per_task": [
                {
                    "task_id": t.task_id,
                    "cost_usd": round(t.total_cost_usd, 8),
                    "tokens": t.total_tokens,
                    "status": t.status,
                    "wall_time_ms": t.wall_time_ms,
                }
                for t in tasks
            ],
        }

    # ── Event history ─────────────────────────────────────────────────────────

    @app.get("/api/events")
    async def get_events(task_id: str | None = None, limit: int = 200) -> list[dict]:
        return [e.to_dict() for e in _bus.get_history(task_id=task_id, limit=limit)]

    # ── WebSocket ─────────────────────────────────────────────────────────────

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        _ws_clients.append(websocket)

        # Replay recent history so the client gets current state immediately
        for event in _bus.get_history(limit=100):
            try:
                await websocket.send_json(event.to_dict())
            except Exception:
                break

        try:
            while True:
                await websocket.receive_text()  # keep-alive ping
        except WebSocketDisconnect:
            pass
        finally:
            try:
                _ws_clients.remove(websocket)
            except ValueError:
                pass

    # ── OpenAI-compatible proxy ───────────────────────────────────────────────

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest) -> dict:
        """
        Drop-in OpenAI-compatible endpoint.

        Point any OpenAI SDK client at http://localhost:8000 and set
        model="axon" to route completions through axon's
        full verification pipeline.
        """
        # Use the last user message as the task
        user_msgs = [m for m in req.messages if m.role == "user"]
        if not user_msgs:
            raise HTTPException(status_code=400, detail="No user message provided")
        task = user_msgs[-1].content
        model = _model if req.model in ("axon", "axon/0.5.0") else req.model

        mesh = _get_mesh(model)
        result = await mesh.run(task)

        return {
            "id": f"chatcmpl-{result.task_id}",
            "object": "chat.completion",
            "created": int(datetime.now().timestamp()),
            "model": "axon/0.5.0",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.output},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": result.total_tokens,
                "total_tokens": result.total_tokens,
            },
            # axon-specific metadata
            "axon": {
                "cost_usd": result.total_cost_usd,
                "wall_time_ms": result.wall_time_ms,
                "accuracy_layers": result.accuracy_layers_triggered,
                "agents_used": result.agents_used,
                "batches_executed": result.batches_executed,
                "status": result.status.value,
            },
        }

    return app


# ── Background task runner ────────────────────────────────────────────────────

async def _run_task(
    task_id: str,
    req: TaskRequest,
    record: TaskRecord,
    tasks: dict,
    bus: EventBus,
    get_mesh: Any,
) -> None:
    try:
        mesh = get_mesh(req.model)
        result = await mesh.run(req.task)

        record.status = result.status.value
        record.output = result.output
        record.total_tokens = result.total_tokens
        record.total_cost_usd = result.total_cost_usd
        record.wall_time_ms = result.wall_time_ms
        record.batches_executed = result.batches_executed
        record.agents_used = result.agents_used
        record.accuracy_layers = result.accuracy_layers_triggered
        record.errors = result.errors
        record.completed_at = datetime.now().isoformat()

        # Serialize agent results (exclude non-serializable fields)
        record.agent_results = [
            {
                "sub_task_id": r.sub_task_id,
                "agent_type": r.agent_type.value if hasattr(r.agent_type, "value") else str(r.agent_type),
                "status": r.status.value if hasattr(r.status, "value") else str(r.status),
                "output": (r.output or "")[:1000],
                "tokens_used": r.tokens_used,
                "cost_usd": r.cost_usd,
                "accuracy_layers_triggered": r.accuracy_layers_triggered,
                "error_message": r.error_message or "",
            }
            for r in (result.agent_results or [])
        ]

        await bus.emit(MeshEvent(
            type=EventType.TASK_COMPLETED,
            task_id=task_id,
            data={
                "status": record.status,
                "output_preview": result.output[:400],
                "total_tokens": result.total_tokens,
                "total_cost_usd": result.total_cost_usd,
                "wall_time_ms": result.wall_time_ms,
                "agents_used": result.agents_used,
                "batches_executed": result.batches_executed,
                "accuracy_layers": result.accuracy_layers_triggered,
                "errors": result.errors,
            },
        ))

    except Exception as exc:
        logger.exception(f"Task {task_id} failed with unhandled exception")
        record.status = "failed"
        record.errors = [str(exc)]
        record.completed_at = datetime.now().isoformat()
        await bus.emit(MeshEvent(
            type=EventType.TASK_FAILED,
            task_id=task_id,
            data={"error": str(exc)},
        ))


# ── Module-level app instance (for uvicorn) ───────────────────────────────────

app = create_app()
