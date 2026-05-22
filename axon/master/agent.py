"""
Master Agent — the central state machine and orchestrator.

The Master Agent is a task router and state machine. It does NOT write
code, do research, browse the web, or run commands. Its exclusive
responsibilities are understanding, decomposing, dispatching, monitoring,
aggregating, and triggering memory updates.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from axon.accuracy.engine import AccuracyEngine
from axon.llm.router import ModelRouter
from axon.master.brief_writer import BriefWriter
from axon.master.decomposer import TaskDecomposer
from axon.master.failure_handler import FailureHandler, FailureStrategy
from axon.master.router import AgentRouter
from axon.protocol.brief import (
    AgentResult,
    DependencyGraph,
    TaskStatus,
)
from axon.safety.gate import SafetyGate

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


class MasterAgent:
    """
    The Master Agent state machine.

    Orchestrates the entire task execution pipeline:
    1. Decompose task → dependency graph
    2. Write briefs for each sub-task
    3. Dispatch agents with token budgets
    4. Monitor execution
    5. Handle failures (retry/re-decompose/escalate)
    6. Run accuracy verification
    7. Aggregate results
    """

    def __init__(
        self,
        model_router: ModelRouter | None = None,
        accuracy_engine: AccuracyEngine | None = None,
        safety_gate: SafetyGate | None = None,
    ) -> None:
        self.model_router = model_router or ModelRouter()
        self.accuracy_engine = accuracy_engine or AccuracyEngine()
        self.safety_gate = safety_gate or SafetyGate()

        # Sub-components
        self.decomposer = TaskDecomposer(model_router=self.model_router)
        self.brief_writer = BriefWriter(model_router=self.model_router)
        self.agent_router = AgentRouter(model_router=self.model_router)
        self.failure_handler = FailureHandler()

    async def execute_task(self, task: str) -> TaskExecutionResult:
        """
        Execute a complete task from natural language to result.

        This is the main entry point for the Master Agent state machine.

        Args:
            task: Natural language task description

        Returns:
            TaskExecutionResult with all outputs, metrics, and audit
        """
        start_time = time.time()
        all_results: list[AgentResult] = []
        completed_outputs: dict[str, str] = {}

        logger.info(f"Master Agent: starting task execution")

        try:
            # ── Step 1: Decompose ─────────────────────────────────────
            logger.info("Step 1: Decomposing task into dependency graph")
            graph = await self.decomposer.decompose(task)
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
                return TaskExecutionResult(
                    task_id=graph.task_id,
                    original_task=task,
                    status=TaskStatus.FAILED,
                    output=await self._aggregate_outputs(completed_outputs, task),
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
            final_output = await self._aggregate_outputs(completed_outputs, task)
            all_files = []
            for r in all_results:
                all_files.extend(r.files_modified)

            elapsed = (time.time() - start_time) * 1000

            total_tokens = sum(r.tokens_used for r in all_results)
            total_cost = sum(r.cost_usd for r in all_results)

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
            logger.error(f"Master Agent: task execution failed: {e}")
            return TaskExecutionResult(
                task_id="error",
                original_task=task,
                status=TaskStatus.FAILED,
                agent_results=all_results,
                wall_time_ms=elapsed,
                errors=[str(e)],
            )

    async def _execute_batch(
        self,
        batch_task_ids: list[str],
        graph: DependencyGraph,
        completed_outputs: dict[str, str],
    ) -> list[AgentResult]:
        """Execute all tasks in a batch (could be parallel in future)."""
        import asyncio

        async def run_single(task_id: str) -> AgentResult:
            sub_task = graph.nodes[task_id]

            # Write brief with dependency context
            dep_outputs = {
                dep_id: completed_outputs[dep_id]
                for dep_id in sub_task.depends_on
                if dep_id in completed_outputs
            }

            brief = await self.brief_writer.write_brief(
                sub_task=sub_task,
                original_task=graph.original_task,
                task_id=graph.task_id,
                completed_results=dep_outputs,
            )
            max_attempts = self.failure_handler.max_retries + 1
            latest_result: AgentResult | None = None

            for attempt in range(max_attempts):
                result = await self.agent_router.dispatch(brief)

                if result.succeeded:
                    accuracy_result = await self.accuracy_engine.verify(
                        output=result.output,
                        output_type=result.output_type,
                        requires_executable_grounding=brief.requires_executable_grounding,
                    )
                    result.accuracy_layers_triggered = accuracy_result.layers_triggered
                    if accuracy_result.final_output:
                        result.output = accuracy_result.final_output
                    if not accuracy_result.passed:
                        result.status = TaskStatus.FAILED
                        result.error_message = (
                            f"Accuracy verification failed: "
                            f"{accuracy_result.escalation_reason or 'unknown reason'}"
                        )
                        result.error_trace = str(accuracy_result.layer_results)

                if result.succeeded:
                    return result

                latest_result = result
                decision = self.failure_handler.handle_failure(
                    result=result,
                    sub_task=sub_task,
                    is_blocking=self._is_blocking(task_id, graph),
                )

                if decision.strategy == FailureStrategy.RETRY and attempt < max_attempts - 1:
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

        # Execute all tasks in batch concurrently with a staggered delay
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
                final_results.append(AgentResult(
                    task_id=graph.task_id,
                    sub_task_id=batch_task_ids[i],
                    agent_type=graph.nodes[batch_task_ids[i]].assigned_agent,
                    status=TaskStatus.FAILED,
                    error_message=str(result),
                ))
            else:
                final_results.append(result)

        return final_results

    async def _aggregate_outputs(self, completed_outputs: dict[str, str], original_task: str) -> str:
        """Synthesize all completed outputs into a final unified result."""
        if not completed_outputs:
            return "No outputs produced."

        parts = []
        for task_id, output in completed_outputs.items():
            parts.append(f"### [{task_id}]\n{output}")

        combined_raw = "\n\n".join(parts)

        # If there's only one output, no need to synthesize
        if len(completed_outputs) == 1:
            return list(completed_outputs.values())[0]

        logger.info("Synthesizing unified final output...")
        
        prompt = f"""
Multiple agents completed parts of this task: "{original_task}"

Their outputs:
{combined_raw}

Synthesize these into ONE complete, unified solution.
Combine all code into a single working module.
Remove duplicates. Ensure functions call each other correctly.
Output only the final unified solution.
"""
        try:
            from axon.llm.router import OperationType
            client = self.model_router.get_client(OperationType.AGENT_EXECUTION)
            result = await client.complete(
                prompt=prompt,
                system_prompt="You are an expert technical synthesizer.",
            )
            return result.content
        except Exception as e:
            logger.warning(f"Synthesis failed, returning raw results: {e}")
            return combined_raw

    def _is_blocking(self, task_id: str, graph: DependencyGraph) -> bool:
        """Check if a task blocks other tasks."""
        for node in graph.nodes.values():
            if task_id in node.depends_on:
                return True
        return False
