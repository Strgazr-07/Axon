"""Progressive batch-by-batch planning utilities."""

from __future__ import annotations

from dataclasses import dataclass

from axon.protocol.brief import DependencyGraph, SubTask


@dataclass
class ProgressiveBatch:
    """One executable batch returned by progressive planning."""

    index: int
    task_ids: list[str]


class ProgressivePlanner:
    """
    Compute next executable batch from dependency satisfaction.

    Supports re-evaluation after each batch completion rather than relying
    purely on a static upfront execution order.
    """

    def __init__(self, graph: DependencyGraph) -> None:
        self.graph = graph
        self._completed: set[str] = set()
        self._issued_batches = 0

    def mark_completed(self, task_ids: list[str]) -> None:
        self._completed.update(task_ids)

    def next_batch(self) -> ProgressiveBatch | None:
        pending = [
            task
            for task in self.graph.nodes.values()
            if task.id not in self._completed
        ]
        if not pending:
            return None

        ready = [
            task.id
            for task in pending
            if set(task.depends_on).issubset(self._completed)
        ]
        if not ready:
            # Deadlock or cyclic dependency fallback: return one pending task.
            ready = [pending[0].id]

        batch = ProgressiveBatch(index=self._issued_batches, task_ids=ready)
        self._issued_batches += 1
        return batch

    def remaining_count(self) -> int:
        return len(self.graph.nodes) - len(self._completed)

    def reset(self) -> None:
        self._completed.clear()
        self._issued_batches = 0

    def append_retry_task(self, failed_task: SubTask, reason: str) -> str:
        """
        Append a retry sub-task for progressive re-planning after failure.
        """
        retry_id = f"{failed_task.id}-retry-{self._issued_batches}"
        retry_task = failed_task.model_copy(
            update={
                "id": retry_id,
                "description": (
                    f"{failed_task.description}\n\n"
                    f"Retry context: previous attempt failed. Reason: {reason}"
                ),
                "depends_on": list(set(failed_task.depends_on + [failed_task.id])),
            }
        )
        self.graph.nodes[retry_id] = retry_task
        return retry_id
