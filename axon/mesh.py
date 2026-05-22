"""
axon — main entry point (v0.5).

Single-model architecture: one model, all roles, different prompts.

Usage:
    from axon.mesh import axon

    mesh = axon()                               # default: groq free tier
    mesh = axon(model="claude-sonnet-4-6")   # quality-optimized
    result = await mesh.run("Add rate limiting to the auth API")
    print(result.output)
    print(f"Cost: ${result.total_cost_usd:.4f}")
"""

from __future__ import annotations

import logging
from typing import Any

from axon.accuracy.engine import AccuracyEngine
from axon.accuracy.profiles import AccuracyProfileConfig, AccuracyProfileLevel, get_profile
from axon.context.zone_manager import ZoneAwareContext
from axon.interface.job_queue import AsyncJobQueue, Job, JobSubmission
from axon.interface.streaming import StreamEvent, StreamingEventEmitter
from axon.llm.router import ModelClient
from axon.memory.models import Crystal, CrystalScope
from axon.memory.runtime import MemoryRuntime
from axon.observability.audit import AuditLog
from axon.observability.cost_tracker import CostTracker
from axon.orchestrator.python_orchestrator import PythonOrchestrator, TaskExecutionResult
from axon.protocol.brief import AccuracyProfile as BriefAccuracyProfile
from axon.roles.registry import RoleRegistry
from axon.safety.gate import SafetyGate

logger = logging.getLogger(__name__)


class axon:
    """
    axon — the primary public API (v0.5).

    Single-model architecture:
      One model handles all roles (planner, coder, researcher, etc.).
      Differentiation is through prompts, not model selection.

    Usage:
        mesh = axon()  # uses free-tier Groq by default
        result = await mesh.run("Build a REST API for user management")
    """

    def __init__(
        self,
        model: str = "groq/llama-3.3-70b-versatile",
        accuracy_level: AccuracyProfileLevel = AccuracyProfileLevel.FAST,
        accuracy: AccuracyProfileLevel | BriefAccuracyProfile | str | None = None,
        accuracy_config: AccuracyProfileConfig | None = None,
        audit_log_path: str = "axon_audit.jsonl",
        context_ceiling: int = 20_000,
    ) -> None:
        """
        Initialize axon.

        Args:
            model: Model name (any LiteLLM-compatible string).
                   Examples: "groq/llama-3.3-70b-versatile",
                             "claude-sonnet-4-6", "gpt-4o-mini"
            accuracy_level: Default accuracy profile level
            accuracy: Alias for accuracy_level (accepts enum or string)
            accuracy_config: Override accuracy config
            audit_log_path: Path for the audit log file
            context_ceiling: Max tokens per LLM call (default 20K)
        """
        # Configure single model
        self.model_client = ModelClient(model=model)

        # Configure role registry (all roles use the same model)
        self.registry = RoleRegistry(model=self.model_client)

        # Configure accuracy
        resolved_level = self._resolve_accuracy_level(accuracy, accuracy_level)
        self.accuracy_config = accuracy_config or get_profile(resolved_level)
        self.accuracy_engine = AccuracyEngine(
            profile=self.accuracy_config,
            model=self.model_client,
        )

        # Configure context
        self.context_manager = ZoneAwareContext(total_ceiling=context_ceiling)

        # Configure safety
        self.safety_gate = SafetyGate()

        # Configure observability
        self.audit_log = AuditLog(path=audit_log_path)
        self.cost_tracker = CostTracker()

        # Configure orchestrator (coded state machine — no LLM for orchestration)
        self.orchestrator = PythonOrchestrator(
            registry=self.registry,
            accuracy_engine=self.accuracy_engine,
            safety_gate=self.safety_gate,
        )

        # Memory runtime (crystal storage + invalidation)
        self.memory = MemoryRuntime()

        # Streaming + async job queue (used by server / dashboard / SDK callers)
        self.stream_emitter = StreamingEventEmitter()
        self.job_queue = AsyncJobQueue(
            worker=self._job_worker,
            emitter=self.stream_emitter,
        )

        logger.info(
            f"axon v0.5 initialized: "
            f"model={model}, "
            f"accuracy={self.accuracy_config.name}, "
            f"ceiling={context_ceiling}"
        )

    async def run(self, task: str) -> TaskExecutionResult:
        """
        Execute a task through the axon pipeline.

        Args:
            task: Natural language task description

        Returns:
            TaskExecutionResult with output, metrics, and audit trail
        """
        logger.info(f"axon: executing task ({len(task)} chars)")

        # Execute through the Python Orchestrator
        result = await self.orchestrator.run(task)

        # Track costs
        self.cost_tracker.track(
            task_id=result.task_id,
            agent_name="orchestrator",
            tokens_used=result.total_tokens,
            cost_usd=result.total_cost_usd,
        )

        # Log to audit
        self.audit_log.log_agent_action(
            task_id=result.task_id,
            sub_task_id="",
            agent="orchestrator",
            action="task_completed",
            outcome=result.status.value,
            tokens_used=result.total_tokens,
            cost_usd=result.total_cost_usd,
            wall_time_ms=result.wall_time_ms,
            batches=result.batches_executed,
            agents=result.agents_used,
        )

        logger.info(
            f"axon: task complete. "
            f"Status={result.status.value}, "
            f"Tokens={result.total_tokens}, "
            f"Cost=${result.total_cost_usd:.6f}, "
            f"Time={result.wall_time_ms:.0f}ms"
        )

        return result

    async def _job_worker(self, task: str) -> TaskExecutionResult:
        return await self.run(task)

    async def stream_task(self, task: str) -> Any:
        """Run a task and stream progress events. Returns the job id for subscription."""
        submission = await self.job_queue.submit(task)
        return submission

    async def submit(self, task: str, webhook_url: str | None = None) -> JobSubmission:
        """Submit a task to the async job queue."""
        return await self.job_queue.submit(task, webhook_url=webhook_url)

    def get_job(self, job_id: str) -> Job | None:
        """Get a job's current status."""
        return self.job_queue.get_status(job_id)

    async def wait_for_job(self, job_id: str, timeout: float | None = None) -> Job:
        """Block until a job completes."""
        return await self.job_queue.wait(job_id, timeout=timeout)

    async def shutdown(self) -> None:
        """Tear down the job queue worker loop."""
        await self.job_queue.shutdown()

    def add_crystal(
        self,
        rule: str,
        scope: CrystalScope | str = CrystalScope.GLOBAL,
        *,
        confidence: float = 0.6,
        metadata: dict | None = None,
    ) -> Crystal:
        """Add a memory crystal (learned heuristic or rule)."""
        if isinstance(scope, str):
            scope_enum = CrystalScope(scope.lower())
        else:
            scope_enum = scope
        return self.memory.add_crystal(
            rule=rule,
            scope=scope_enum,
            confidence=confidence,
            metadata=metadata,
        )

    def list_crystals(self) -> list[Crystal]:
        """List all stored memory crystals."""
        return self.memory.versioner.list_all()

    def register_role(self, name: str, config: Any) -> None:
        """Register a custom role configuration."""
        self.registry.register(name, config)

    def get_cost_summary(self) -> dict:
        """Get a summary of all costs incurred."""
        return self.cost_tracker.get_summary()

    def get_context_health(self) -> dict:
        """Get context health metrics."""
        report = self.context_manager.get_health_report()
        return {
            "zone_b_avg_fill_rate": report.zone_b_avg_fill_rate,
            "evictions": report.evictions_this_task,
            "tokens_saved": report.tokens_saved_by_eviction,
            "attention_quality": report.estimated_attention_quality,
        }

    @staticmethod
    def _resolve_accuracy_level(
        value: AccuracyProfileLevel | BriefAccuracyProfile | str | None,
        fallback: AccuracyProfileLevel | BriefAccuracyProfile | str,
    ) -> AccuracyProfileLevel:
        def _coerce(v: Any) -> AccuracyProfileLevel | None:
            if isinstance(v, AccuracyProfileLevel):
                return v
            if isinstance(v, BriefAccuracyProfile):
                return AccuracyProfileLevel[v.name]
            if isinstance(v, str):
                normalized = v.strip().upper()
                if normalized in AccuracyProfileLevel.__members__:
                    return AccuracyProfileLevel[normalized]
            return None

        if value is not None:
            coerced = _coerce(value)
            if coerced is not None:
                return coerced
        coerced_fallback = _coerce(fallback)
        if coerced_fallback is not None:
            return coerced_fallback
        return AccuracyProfileLevel.FAST
