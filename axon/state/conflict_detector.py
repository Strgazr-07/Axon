"""File-level conflict detection for plan-time parallel safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from axon.protocol.brief import DependencyGraph, SubTask


@dataclass
class Conflict:
    """Represents a file overlap conflict between sub-tasks."""

    batch_index: int
    file_path: str
    task_ids: list[str]
    reason: str = "parallel_file_overlap"


@dataclass
class ConflictReport:
    """Result of conflict scan."""

    has_conflicts: bool
    conflicts: list[Conflict] = field(default_factory=list)


class FileConflictDetector:
    """
    Detect conflicting parallel tasks by planned file touch sets.

    By convention, planner can provide target files in:
      `sub_task.expected_output_schema["target_files"]` (list[str]).
    """

    def detect_batch_conflicts(self, graph: DependencyGraph) -> ConflictReport:
        conflicts: list[Conflict] = []
        for batch_index, task_ids in enumerate(graph.execution_order):
            file_map: dict[str, list[str]] = {}
            for task_id in task_ids:
                sub_task = graph.nodes.get(task_id)
                if not sub_task:
                    continue
                for file_path in self.extract_target_files(sub_task):
                    file_map.setdefault(file_path, []).append(task_id)

            for file_path, owners in file_map.items():
                if len(owners) < 2:
                    continue
                # If tasks explicitly depend on each other, conflict is less severe.
                if self._all_serialized(owners, graph):
                    continue
                conflicts.append(
                    Conflict(
                        batch_index=batch_index,
                        file_path=file_path,
                        task_ids=sorted(set(owners)),
                    )
                )

        return ConflictReport(has_conflicts=bool(conflicts), conflicts=conflicts)

    @staticmethod
    def extract_target_files(sub_task: SubTask) -> list[str]:
        schema = sub_task.expected_output_schema or {}
        candidates = schema.get("target_files") or schema.get("files") or []
        if not isinstance(candidates, list):
            return []
        normalized: list[str] = []
        for raw in candidates:
            if not isinstance(raw, str):
                continue
            normalized.append(str(Path(raw).as_posix()).lower())
        return normalized

    @staticmethod
    def _all_serialized(task_ids: list[str], graph: DependencyGraph) -> bool:
        task_set = set(task_ids)
        for task_id in task_ids:
            deps = set(graph.nodes[task_id].depends_on)
            others = task_set - {task_id}
            if not others.intersection(deps):
                return False
        return True

    def serialize_conflicts(self, graph: DependencyGraph, report: ConflictReport) -> DependencyGraph:
        """
        Rewrite execution order to avoid same-batch file conflicts.

        Conflicting tasks are moved into new sequential batches after their original batch.
        """
        if not report.has_conflicts:
            return graph

        execution = [list(batch) for batch in graph.execution_order]
        for conflict in report.conflicts:
            batch_idx = conflict.batch_index
            if batch_idx >= len(execution):
                continue
            batch = execution[batch_idx]
            # Keep one owner in original batch, push others to later batches.
            owners = [task for task in conflict.task_ids if task in batch]
            if len(owners) < 2:
                continue
            keep = owners[0]
            move = owners[1:]

            for task_id in move:
                if task_id in batch:
                    batch.remove(task_id)
                insertion = batch_idx + 1
                while len(execution) <= insertion:
                    execution.append([])
                execution[insertion].append(task_id)
                # Ensure dependency to preserve write order.
                depends = set(graph.nodes[task_id].depends_on)
                depends.add(keep)
                graph.nodes[task_id].depends_on = sorted(depends)

        graph.execution_order = [batch for batch in execution if batch]
        return graph
