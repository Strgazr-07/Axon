"""
Async Parallel Executor — DAG-aware parallel task execution.

Executes sub-tasks respecting dependency constraints while
maximizing parallelism. Independent tasks run simultaneously.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)


@dataclass
class ParallelExecutionResult:
    """Result of parallel batch execution."""
    completed: dict[str, Any] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    total_wall_time_ms: float = 0.0
    tasks_executed: int = 0


class AsyncParallelExecutor:
    """
    DAG-aware parallel task executor.

    Given a dependency graph, executes tasks respecting dependencies
    while running independent tasks simultaneously.
    """

    def __init__(self, max_concurrent: int = 10) -> None:
        self.max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def execute_batch(
        self,
        task_ids: list[str],
        run_fn: Callable[[str], Awaitable[Any]],
    ) -> ParallelExecutionResult:
        """
        Execute a batch of tasks in parallel.

        Args:
            task_ids: List of task IDs to execute
            run_fn: Async function that executes a single task by ID

        Returns:
            ParallelExecutionResult with completed/failed tasks
        """
        start_time = time.time()
        result = ParallelExecutionResult()

        async def guarded_run(task_id: str) -> tuple[str, Any | None, str | None]:
            async with self._semaphore:
                try:
                    output = await run_fn(task_id)
                    return (task_id, output, None)
                except Exception as e:
                    logger.error(f"Task {task_id} failed: {e}")
                    return (task_id, None, str(e))

        # Execute all tasks concurrently
        tasks = [guarded_run(tid) for tid in task_ids]
        outcomes = await asyncio.gather(*tasks)

        for task_id, output, error in outcomes:
            if error is None:
                result.completed[task_id] = output
            else:
                result.failed[task_id] = error
            result.tasks_executed += 1

        result.total_wall_time_ms = (time.time() - start_time) * 1000

        logger.info(
            f"Parallel batch: {len(result.completed)} completed, "
            f"{len(result.failed)} failed, "
            f"{result.total_wall_time_ms:.0f}ms wall time"
        )

        return result

    async def execute_dag(
        self,
        execution_order: list[list[str]],
        run_fn: Callable[[str], Awaitable[Any]],
    ) -> ParallelExecutionResult:
        """
        Execute tasks following DAG ordering.

        Each batch runs in parallel. Batches execute sequentially.

        Args:
            execution_order: List of batches, each batch is a list of task IDs
            run_fn: Async function that executes a single task by ID

        Returns:
            Combined ParallelExecutionResult
        """
        combined = ParallelExecutionResult()
        start_time = time.time()

        for batch_idx, batch in enumerate(execution_order):
            logger.info(
                f"DAG batch {batch_idx + 1}/{len(execution_order)}: "
                f"{len(batch)} tasks"
            )
            batch_result = await self.execute_batch(batch, run_fn)
            combined.completed.update(batch_result.completed)
            combined.failed.update(batch_result.failed)
            combined.tasks_executed += batch_result.tasks_executed

            # Stop if batch had failures (configurable)
            if batch_result.failed:
                logger.warning(
                    f"Batch {batch_idx + 1} had failures: "
                    f"{list(batch_result.failed.keys())}"
                )

        combined.total_wall_time_ms = (time.time() - start_time) * 1000
        return combined
