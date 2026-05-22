"""
Python Orchestrator — coded state machine (v0.5).

Replaces the v0.4 MasterAgent LLM-based orchestrator.
The ONLY LLM call the orchestrator makes is to the planner role
for task decomposition. After that, execution is deterministic code.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from axon.accuracy.engine import AccuracyEngine
from axon.master.failure_handler import FailureHandler, FailureStrategy
from axon.orchestrator.plan_validator import PlanValidator
from axon.planning.brief_quality_scorer import BriefQualityScorer
from axon.planning.plan_validator import PlanningGuard
from axon.protocol.brief import (
    AgentBrief,
    AgentResult,
    ContextChunk,
    DependencyGraph,
    TaskStatus,
    ZoneAContent,
)
from axon.roles.registry import RoleRegistry
from axon.safety.gate import SafetyGate
from axon.state.conflict_detector import FileConflictDetector
from axon.state.git_manager import GitStateManager

logger = logging.getLogger(__name__)


@dataclass
class TaskExecutionResult:
    """Complete result of a task execution."""

    task_id: str
    original_task: str
    status: TaskStatus = TaskStatus.COMPLETED

    # Results
    output: str = ""
    agent_results: list[AgentResult] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)

    # Metrics
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    wall_time_ms: float = 0.0
    batches_executed: int = 0
    agents_used: int = 0

    # Accuracy
    accuracy_layers_triggered: list[str] = field(default_factory=list)

    # Graph
    dependency_graph: DependencyGraph | None = None

    # Errors
    errors: list[str] = field(default_factory=list)
    escalated: bool = False
    escalation_reason: str = ""


class PythonOrchestrator:
    """
    Coded state machine orchestrator (v0.5).

    No LLM calls for orchestration decisions — those are all coded logic.
    The only LLM call is to the planner role for task decomposition.

    Flow:
        1. Call planner role → structured Plan (JSON)
        2. Validate plan (PlanValidator)
        3. Execute batches: asyncio.gather for parallel sub-tasks
        4. Each output → AccuracyEngine.verify()
        5. Handle failures (coded retry logic)
        6. Aggregate results
        7. Return TaskExecutionResult
    """

    def __init__(
        self,
        registry: RoleRegistry,
        accuracy_engine: AccuracyEngine | None = None,
        safety_gate: SafetyGate | None = None,
        git_state_manager: GitStateManager | None = None,
        brief_scorer: BriefQualityScorer | None = None,
    ) -> None:
        self.registry = registry
        self.accuracy_engine = accuracy_engine or AccuracyEngine()
        self.safety_gate = safety_gate or SafetyGate()
        self.plan_validator = PlanValidator()
        self.failure_handler = FailureHandler()
        self.git_state = git_state_manager or GitStateManager()
        self.brief_scorer = brief_scorer or BriefQualityScorer()
        self.planning_guard = PlanningGuard()
        self.conflict_detector = FileConflictDetector()

    async def run(self, task: str) -> TaskExecutionResult:
        """
        Execute a complete task using the coded orchestration pipeline.

        Args:
            task: Natural language task description

        Returns:
            TaskExecutionResult with all outputs, metrics, and audit
        """
        start_time = time.time()
        all_results: list[AgentResult] = []
        completed_outputs: dict[str, str] = {}
        active_task_id = ""

        logger.info("Orchestrator: starting task execution")

        try:
            # ── Step 1: Plan (single LLM call via planner role) ────────
            logger.info("Step 1: Decomposing task via planner role")
            graph = await self._decompose(task)
            active_task_id = graph.task_id

            validation = self.planning_guard.validate(graph)
            if not validation.approved:
                summaries = [f"[Q{issue.question}] {issue.issue}" for issue in validation.issues]
                logger.warning("Planning guard issues: %s", " | ".join(summaries))

            conflict_report = self.conflict_detector.detect_batch_conflicts(graph)
            if conflict_report.has_conflicts:
                logger.warning(
                    "Detected %d file-level conflicts; serializing affected tasks.",
                    len(conflict_report.conflicts),
                )
                graph = self.conflict_detector.serialize_conflicts(graph, conflict_report)

            try:
                self.git_state.begin_task(graph.task_id)
            except Exception as exc:
                logger.warning(f"Git state initialization skipped: {exc}")
            logger.info(
                f"Decomposed into {len(graph.nodes)} sub-tasks, "
                f"{len(graph.execution_order)} batches"
            )

            # ── Step 2: Execute batch by batch ────────────────────────
            for batch_idx, batch_task_ids in enumerate(graph.execution_order):
                logger.info(
                    f"Step 2: Executing batch {batch_idx + 1}/"
                    f"{len(graph.execution_order)} "
                    f"({len(batch_task_ids)} tasks)"
                )

                batch_results = await self._execute_batch(
                    batch_task_ids=batch_task_ids,
                    graph=graph,
                    completed_outputs=completed_outputs,
                )

                # Process results
                for result in batch_results:
                    all_results.append(result)

                    if result.succeeded:
                        completed_outputs[result.sub_task_id] = result.output
                        graph.mark_complete(result.sub_task_id)
                    else:
                        if result.status == TaskStatus.ESCALATED:
                            elapsed = (time.time() - start_time) * 1000
                            all_files = []
                            for r in all_results:
                                all_files.extend(r.files_modified)
                            total_tokens = sum(r.tokens_used for r in all_results)
                            total_cost = sum(r.cost_usd for r in all_results)
                            self._rollback_state(graph.task_id)
                            return TaskExecutionResult(
                                task_id=graph.task_id,
                                original_task=task,
                                status=TaskStatus.ESCALATED,
                                agent_results=all_results,
                                files_modified=list(set(all_files)),
                                total_tokens=total_tokens,
                                total_cost_usd=total_cost,
                                wall_time_ms=elapsed,
                                batches_executed=batch_idx + 1,
                                agents_used=len(all_results),
                                escalated=True,
                                escalation_reason=result.error_message,
                                dependency_graph=graph,
                            )

            # Check for any failed results
            failed_results = [r for r in all_results if not r.succeeded]
            if failed_results:
                elapsed = (time.time() - start_time) * 1000
                all_files = []
                for r in all_results:
                    all_files.extend(r.files_modified)
                total_tokens = sum(r.tokens_used for r in all_results)
                total_cost = sum(r.cost_usd for r in all_results)
                errors = [
                    f"{r.sub_task_id}: {r.error_message or 'sub-task failed'}"
                    for r in failed_results
                ]
                self._rollback_state(graph.task_id)
                return TaskExecutionResult(
                    task_id=graph.task_id,
                    original_task=task,
                    status=TaskStatus.FAILED,
                    output=self._aggregate_outputs(completed_outputs, task),
                    agent_results=all_results,
                    files_modified=list(set(all_files)),
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost,
                    wall_time_ms=elapsed,
                    errors=errors,
                    batches_executed=len(graph.execution_order),
                    agents_used=len(all_results),
                    dependency_graph=graph,
                )

            # ── Step 3: Aggregate results ─────────────────────────────
            logger.info("Step 3: Aggregating results")
            final_output = await self._synthesize_outputs(completed_outputs, task)
            all_files = []
            for r in all_results:
                all_files.extend(r.files_modified)

            elapsed = (time.time() - start_time) * 1000
            total_tokens = sum(r.tokens_used for r in all_results)
            total_cost = sum(r.cost_usd for r in all_results)
            self._finalize_state(graph.task_id)

            return TaskExecutionResult(
                task_id=graph.task_id,
                original_task=task,
                status=TaskStatus.COMPLETED,
                output=final_output,
                agent_results=all_results,
                files_modified=list(set(all_files)),
                total_tokens=total_tokens,
                total_cost_usd=total_cost,
                wall_time_ms=elapsed,
                batches_executed=len(graph.execution_order),
                agents_used=len(all_results),
                dependency_graph=graph,
            )

        except Exception as e:
            elapsed = (time.time() - start_time) * 1000
            logger.error(f"Orchestrator: task execution failed: {e}")
            if active_task_id:
                self._rollback_state(active_task_id)
            return TaskExecutionResult(
                task_id="error",
                original_task=task,
                status=TaskStatus.FAILED,
                agent_results=all_results,
                wall_time_ms=elapsed,
                errors=[str(e)],
            )

    # ── Private methods ────────────────────────────────────────────────────

    async def _decompose(self, task: str) -> DependencyGraph:
        """Call the planner role and validate the result."""
        if self.plan_validator.is_simple_single_function_task(task):
            logger.info(
                "Detected simple function task; using single-task decomposition."
            )
            return self.plan_validator._create_simple_graph(task)

        # Single LLM call: planner role
        result = await self.registry.call(
            role_name="planner",
            prompt=f"TASK TO DECOMPOSE:\n{task}",
            temperature=0.0,
            inject_cot=False,  # planner returns JSON, not CoT
        )

        return self.plan_validator.validate(result.content, task)

    async def _execute_batch(
        self,
        batch_task_ids: list[str],
        graph: DependencyGraph,
        completed_outputs: dict[str, str],
    ) -> list[AgentResult]:
        """Execute all tasks in a batch concurrently."""

        async def run_single(task_id: str) -> AgentResult:
            sub_task = graph.nodes[task_id]

            # Build brief from sub-task and dependency outputs
            dep_outputs = {
                dep_id: completed_outputs[dep_id]
                for dep_id in sub_task.depends_on
                if dep_id in completed_outputs
            }

            brief = self._build_brief(
                sub_task=sub_task,
                original_task=graph.original_task,
                task_id=graph.task_id,
                completed_results=dep_outputs,
            )
            score = self.brief_scorer.score(brief)
            if self.brief_scorer.needs_enrichment(score):
                brief = brief.model_copy(
                    update={
                        "instructions": (
                            f"{brief.instructions}\n\n"
                            f"{self.brief_scorer.build_enrichment(score)}"
                        )
                    }
                )

            max_attempts = self.failure_handler.max_retries + 1
            latest_result: AgentResult | None = None

            for attempt in range(max_attempts):
                # Dispatch via role registry
                result = await self.registry.call_agent(brief)

                if result.succeeded:
                    # Run accuracy verification with token budget
                    # Budget based on output_tokens, not total — we verify the output, not the prompt
                    accuracy_result = await self.accuracy_engine.verify(
                        output=result.output,
                        output_type=result.output_type,
                        requires_executable_grounding=brief.requires_executable_grounding,
                        agent_tokens_used=result.output_tokens or result.tokens_used,
                    )
                    result.accuracy_layers_triggered = (
                        accuracy_result.layers_triggered
                    )
                    if accuracy_result.final_output:
                        result.output = accuracy_result.final_output
                    if not accuracy_result.passed:
                        if accuracy_result.escalate and brief.requires_executable_grounding:
                            # Hard escalation only when executable grounding was explicitly
                            # required for this subtask (i.e. it's a code output that must run).
                            # Text/research/planning outputs never hard-fail here.
                            result.status = TaskStatus.FAILED
                            result.error_message = (
                                f"Accuracy verification failed: "
                                f"{accuracy_result.escalation_reason or 'unknown reason'}"
                            )
                            result.error_trace = str(accuracy_result.layer_results)
                        else:
                            # Soft failure: L2 couldn't execute (text output, or grounding
                            # not required). Accept the output rather than discarding it.
                            logger.warning(
                                "Accuracy soft-fail on %s (%s); accepting output.",
                                brief.sub_task_id,
                                accuracy_result.escalation_reason,
                            )
                            result.accuracy_layers_triggered.append("soft_fail")

                if result.succeeded:
                    return result

                latest_result = result
                decision = self.failure_handler.handle_failure(
                    result=result,
                    sub_task=sub_task,
                    is_blocking=self._is_blocking(task_id, graph),
                )

                if (
                    decision.strategy == FailureStrategy.RETRY
                    and attempt < max_attempts - 1
                ):
                    # If rate-limited, wait before retry
                    if "rate limit" in (decision.reason or "").lower():
                        wait_seconds = self.failure_handler._extract_retry_after_seconds(
                            result.error_message or ""
                        )
                        if wait_seconds > 0:
                            logger.info(f"Rate limited — waiting {wait_seconds}s before retry")
                            await asyncio.sleep(wait_seconds)

                    brief = brief.model_copy(
                        update={
                            "instructions": f"{brief.instructions}\n\n{decision.enrichment}"
                        }
                    )
                    continue

                if decision.strategy == FailureStrategy.ESCALATE:
                    result.status = TaskStatus.ESCALATED
                    result.error_message = decision.reason
                elif not result.error_message:
                    result.error_message = decision.reason

                return result

            assert latest_result is not None
            return latest_result

        # Execute all tasks in batch concurrently with staggered delay
        tasks_list = []
        for i, tid in enumerate(batch_task_ids):

            async def delayed_run(task_id: str, delay: float) -> AgentResult:
                if delay > 0:
                    await asyncio.sleep(delay)
                return await run_single(task_id)

            tasks_list.append(delayed_run(tid, i * 1.5))

        results = await asyncio.gather(*tasks_list, return_exceptions=True)

        # Handle any exceptions from gather
        final_results: list[AgentResult] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                final_results.append(
                    AgentResult(
                        task_id=graph.task_id,
                        sub_task_id=batch_task_ids[i],
                        agent_type=graph.nodes[batch_task_ids[i]].assigned_agent,
                        status=TaskStatus.FAILED,
                        error_message=str(result),
                    )
                )
            else:
                final_results.append(result)

        return final_results

    def _build_brief(
        self,
        sub_task: Any,
        original_task: str,
        task_id: str,
        completed_results: dict[str, str],
    ) -> AgentBrief:
        """Build an AgentBrief directly from sub-task data (no LLM call)."""
        # Build Zone B from completed dependency outputs
        zone_b_chunks = []
        for tid, result_text in completed_results.items():
            zone_b_chunks.append(
                ContextChunk(
                    content=f"Result from [{tid}]:\n{result_text}",
                    token_count=len(result_text) // 4,
                    relevance_score=0.8,
                    recency_score=1.0,
                    importance_score=0.7,
                    source=f"dependency:{tid}",
                )
            )

        # Build full instructions including dependency context
        instructions = sub_task.description
        if completed_results:
            dep_context = "\n\n".join(
                f"[{tid}] completed:\n{text[:500]}"
                for tid, text in completed_results.items()
            )
            instructions = (
                f"{sub_task.description}\n\n"
                f"## Context from completed dependencies\n{dep_context}"
            )

        return AgentBrief(
            task_id=task_id,
            sub_task_id=sub_task.id,
            agent_type=sub_task.assigned_agent,
            instructions=instructions,
            zone_a=ZoneAContent(task_description=sub_task.description),
            zone_b=zone_b_chunks,
            deadline_tokens=sub_task.deadline_tokens,
            risk_budget=sub_task.risk_level,
            accuracy_profile=sub_task.accuracy_profile,
            requires_executable_grounding=sub_task.requires_executable_grounding,
        )

    def _aggregate_outputs(
        self, completed_outputs: dict[str, str], original_task: str
    ) -> str:
        """Simple deterministic aggregation (no LLM)."""
        if not completed_outputs:
            return "No outputs produced."

        if len(completed_outputs) == 1:
            return list(completed_outputs.values())[0]

        parts = []
        for task_id, output in completed_outputs.items():
            parts.append(f"### [{task_id}]\n{output}")

        return "\n\n".join(parts)

    async def _synthesize_outputs(
        self, completed_outputs: dict[str, str], original_task: str
    ) -> str:
        """Synthesize multiple outputs into a unified result via the model."""
        if not completed_outputs:
            return "No outputs produced."

        if len(completed_outputs) == 1:
            return list(completed_outputs.values())[0]

        combined_raw = self._aggregate_outputs(completed_outputs, original_task)

        logger.info("Synthesizing unified final output...")
        try:
            result = await self.registry.call(
                role_name="coder",
                prompt=(
                    f'Multiple agents completed parts of this task: "{original_task}"\n\n'
                    f"Their outputs:\n{combined_raw}\n\n"
                    "Synthesize these into ONE complete, unified solution.\n"
                    "Combine all code into a single working module.\n"
                    "Remove duplicates. Ensure functions call each other correctly.\n"
                    "Output only the final unified solution."
                ),
                inject_cot=False,
            )
            return result.content
        except Exception as e:
            logger.warning(f"Synthesis failed, returning raw results: {e}")
            return combined_raw

    def _rollback_state(self, task_id: str) -> None:
        try:
            self.git_state.rollback_task(task_id)
        except Exception as exc:
            logger.warning(f"Rollback skipped for task {task_id}: {exc}")

    def _finalize_state(self, task_id: str) -> None:
        try:
            self.git_state.finalize_task(task_id, merge_to_base=False)
        except Exception as exc:
            logger.warning(f"Finalize skipped for task {task_id}: {exc}")

    @staticmethod
    def _is_blocking(task_id: str, graph: DependencyGraph) -> bool:
        """Check if a task blocks other tasks."""
        for node in graph.nodes.values():
            if task_id in node.depends_on:
                return True
        return False
