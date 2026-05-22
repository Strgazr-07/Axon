"""
Task Decomposer — converts natural language tasks to DAGs.

Takes a user's task description and uses a large model to decompose
it into a directed acyclic graph of sub-tasks with dependencies.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

from axon.llm.client import LLMClient
from axon.llm.router import ModelRouter, OperationType
from axon.protocol.brief import (
    AccuracyProfile,
    AgentType,
    DependencyGraph,
    Priority,
    RiskLevel,
    SubTask,
)

logger = logging.getLogger(__name__)

DECOMPOSITION_PROMPT = """You are a task decomposition specialist. Break down
a software engineering task into a dependency graph of sub-tasks.

RULES:
1. Each sub-task must be assigned to exactly ONE agent type
2. Dependencies must form a DAG (no cycles)
3. Maximize parallelism — only add dependencies where truly needed
4. Each sub-task must have a clear, specific description
5. SIMPLE tasks (single function/class): MAX 3 batches, MAX 4 sub-tasks
6. MEDIUM tasks (multiple functions/files): MAX 4 batches, MAX 6 sub-tasks
7. COMPLEX tasks (multiple modules): MAX 5 batches, MAX 8 sub-tasks
8. When in doubt, use FEWER batches — prefer parallel tasks over sequential

AVAILABLE AGENTS (use ONLY these — others are not implemented):
- coder:        Write, edit, refactor code
- file_manager: Read, write, search, organize files
- validator:    Run tests, lint, type-check, verify output
- researcher:   Analyze requirements, define specifications

DO NOT USE: shell, browser, data (not yet implemented)

FIELD RULES:
- requires_executable_grounding: true ONLY for "coder" subtasks that produce runnable Python code.
  Set to false for researcher, validator, file_manager, and any planning/analysis subtask.

TASK TO DECOMPOSE:
{task}

Return a JSON object with this exact structure:
{{
  "sub_tasks": [
    {{
      "id": "task-001",
      "description": "Clear description of what to do",
      "assigned_agent": "coder|file_manager|validator|researcher",
      "depends_on": [],
      "risk_level": "read|write|destructive",
      "deadline_tokens": 4000,
      "requires_executable_grounding": false
    }}
  ],
  "execution_order": [
    ["task-001"],
    ["task-002", "task-003"],
    ["task-004"]
  ],
  "estimated_total_cost": 0.01
}}

The execution_order is a list of batches. Tasks in the same batch run in parallel.
Aim for the minimum number of batches that satisfies the dependencies.
"""


class TaskDecomposer:
    """
    Decomposes natural language tasks into dependency graphs.

    Uses a large model for decomposition — this is one of the few
    operations where a large model is justified (needs full reasoning).
    """

    def __init__(self, model_router: ModelRouter | None = None) -> None:
        self.model_router = model_router or ModelRouter()

    async def decompose(self, task: str) -> DependencyGraph:
        """
        Decompose a task into a dependency graph.

        Args:
            task: Natural language task description

        Returns:
            DependencyGraph with sub-tasks and execution order
        """
        if self._is_simple_single_function_task(task):
            logger.info("Detected simple function task; using single-task decomposition.")
            return self._create_simple_graph(task)

        llm = self.model_router.get_client(OperationType.TASK_DECOMPOSITION)

        prompt = DECOMPOSITION_PROMPT.format(task=task)

        result = await llm.complete(
            prompt=prompt,
            system_prompt="You are a task decomposition engine. Return valid JSON only.",
            temperature=0.0,
        )

        try:
            data = result.parse_json()
            return self._build_graph(task, data)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"Failed to parse decomposition: {e}. Creating simple graph.")
            return self._create_simple_graph(task)

    def _build_graph(self, task: str, data: dict[str, Any]) -> DependencyGraph:
        """Build a DependencyGraph from parsed LLM output."""
        graph_id = f"graph-{uuid.uuid4().hex[:8]}"
        nodes: dict[str, SubTask] = {}

        AGENT_TOKEN_BUDGETS = {
            AgentType.CODER: 8000,
            AgentType.VALIDATOR: 8000,
            AgentType.FILE_MANAGER: 2000,
            AgentType.RESEARCHER: 4000,
            AgentType.SHELL: 2000,
        }

        for st in data.get("sub_tasks", []):
            agent_type = self._parse_agent_type(st.get("assigned_agent", "coder"))
            risk = self._parse_risk_level(st.get("risk_level", "read"))
            
            # Use explicit fixed budgets to prevent LLM from setting them too low
            budget = AGENT_TOKEN_BUDGETS.get(agent_type, 4000)

            sub_task = SubTask(
                id=st.get("id", f"task-{uuid.uuid4().hex[:6]}"),
                description=st.get("description", ""),
                assigned_agent=agent_type,
                depends_on=st.get("depends_on", []),
                deadline_tokens=budget,
                risk_level=risk,
                requires_executable_grounding=st.get("requires_executable_grounding", False),
            )
            nodes[sub_task.id] = sub_task

        execution_order = data.get("execution_order", [list(nodes.keys())])

        return DependencyGraph(
            task_id=graph_id,
            original_task=task,
            nodes=nodes,
            execution_order=execution_order,
            estimated_total_cost=data.get("estimated_total_cost", 0.01),
        )

    def _create_simple_graph(self, task: str) -> DependencyGraph:
        """Create a simple single-task graph as fallback."""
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
    def _is_simple_single_function_task(task: str) -> bool:
        """Heuristic: simple one-function requests skip multi-agent decomposition."""
        normalized = task.strip().lower()
        if len(normalized) > 220:
            return False
        return bool(
            re.search(r"\b(write|create|implement)\b.*\bpython\b.*\bfunction\b", normalized)
        )

    @staticmethod
    def _parse_agent_type(value: str) -> AgentType:
        try:
            return AgentType(value)
        except ValueError:
            return AgentType.CODER

    @staticmethod
    def _parse_risk_level(value: str) -> RiskLevel:
        try:
            return RiskLevel(value)
        except ValueError:
            return RiskLevel.READ
