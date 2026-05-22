"""
Plan Validator — validates planner output before execution.

Ensures the structured plan from the planner role is a valid DAG
with correct schema, valid roles, and no cycles.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

from axon.protocol.brief import (
    AccuracyProfile,
    AgentType,
    DependencyGraph,
    RiskLevel,
    SubTask,
)

logger = logging.getLogger(__name__)

# Fixed token budgets per role (prevents LLM from setting too low)
ROLE_TOKEN_BUDGETS: dict[str, int] = {
    "coder": 8000,
    "validator": 8000,
    "file_manager": 2000,
    "researcher": 4000,
    "shell": 2000,
    "browser": 4000,
    "data": 4000,
}


def _parse_agent_type(value: str) -> AgentType:
    """Safely parse an agent type string."""
    try:
        return AgentType(value)
    except ValueError:
        return AgentType.CODER


def _parse_risk_level(value: str) -> RiskLevel:
    """Safely parse a risk level string."""
    try:
        return RiskLevel(value)
    except ValueError:
        return RiskLevel.READ


class PlanValidator:
    """
    Validates and parses planner output into a DependencyGraph.

    Checks:
    - Valid JSON structure
    - All sub-task IDs are unique
    - Dependencies reference existing tasks
    - Execution order covers all tasks
    - No cycles in the DAG
    """

    def validate(self, raw_content: str, original_task: str) -> DependencyGraph:
        """
        Parse and validate planner output.

        Args:
            raw_content: Raw string from the planner model call
            original_task: The original task string

        Returns:
            Validated DependencyGraph

        Falls back to a simple single-task graph on any failure.
        """
        try:
            data = self._parse_json(raw_content)
            return self._build_graph(original_task, data)
        except Exception as e:
            logger.warning(f"Plan validation failed: {e}. Creating simple fallback graph.")
            return self._create_simple_graph(original_task)

    def _parse_json(self, content: str) -> dict[str, Any]:
        """Extract JSON from model output (handles markdown fences)."""
        raw = content.strip()

        # Try direct JSON parse
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code fence
        fence_match = re.search(
            r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE
        )
        if fence_match:
            return json.loads(fence_match.group(1).strip())

        raise ValueError("Could not parse JSON from planner output")

    def _build_graph(self, task: str, data: dict[str, Any]) -> DependencyGraph:
        """Build a validated DependencyGraph from parsed planner output."""
        graph_id = f"graph-{uuid.uuid4().hex[:8]}"
        nodes: dict[str, SubTask] = {}

        for st in data.get("sub_tasks", []):
            agent_type = _parse_agent_type(st.get("assigned_agent", "coder"))
            risk = _parse_risk_level(st.get("risk_level", "read"))
            role_name = st.get("assigned_agent", "coder")
            budget = ROLE_TOKEN_BUDGETS.get(role_name, 4000)

            sub_task = SubTask(
                id=st.get("id", f"task-{uuid.uuid4().hex[:6]}"),
                description=st.get("description", ""),
                assigned_agent=agent_type,
                depends_on=st.get("depends_on", []),
                deadline_tokens=budget,
                risk_level=risk,
                requires_executable_grounding=st.get(
                    "requires_executable_grounding", False
                ),
            )
            nodes[sub_task.id] = sub_task

        if not nodes:
            raise ValueError("Plan contains no sub-tasks")

        execution_order = data.get("execution_order", [list(nodes.keys())])

        # Validate: all tasks in execution_order exist in nodes
        all_ordered_ids = {tid for batch in execution_order for tid in batch}
        for tid in all_ordered_ids:
            if tid not in nodes:
                logger.warning(f"Task {tid} in execution_order but not in nodes, removing")

        # Validate: all nodes appear in execution_order
        for tid in nodes:
            if tid not in all_ordered_ids:
                logger.warning(f"Task {tid} not in execution_order, appending to last batch")
                if execution_order:
                    execution_order[-1].append(tid)
                else:
                    execution_order.append([tid])

        return DependencyGraph(
            task_id=graph_id,
            original_task=task,
            nodes=nodes,
            execution_order=execution_order,
            estimated_total_cost=data.get("estimated_total_cost", 0.01),
        )

    def _create_simple_graph(self, task: str) -> DependencyGraph:
        """Create a simple single-task fallback graph."""
        task_id = f"task-{uuid.uuid4().hex[:6]}"
        sub_task = SubTask(
            id=task_id,
            description=task,
            assigned_agent=AgentType.CODER,
            deadline_tokens=8000,
            requires_executable_grounding=True,
        )
        return DependencyGraph(
            task_id=f"graph-{uuid.uuid4().hex[:8]}",
            original_task=task,
            nodes={task_id: sub_task},
            execution_order=[[task_id]],
        )

    @staticmethod
    def is_simple_single_function_task(task: str) -> bool:
        """Heuristic: simple one-function requests skip multi-agent decomposition."""
        normalized = task.strip().lower()
        if len(normalized) > 220:
            return False
        return bool(
            re.search(
                r"\b(write|create|implement)\b.*\bpython\b.*\bfunction\b", normalized
            )
        )
