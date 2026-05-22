"""
Brief Writer — generates structured AgentBriefs for each sub-task.

Takes a sub-task from the dependency graph and produces a complete,
zone-aware AgentBrief ready for specialist dispatch.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from axon.llm.router import ModelRouter, OperationType
from axon.protocol.brief import (
    AgentBrief,
    ContextChunk,
    SubTask,
    ZoneAContent,
)

logger = logging.getLogger(__name__)

BRIEF_WRITING_PROMPT = """You are writing a detailed brief for a specialist agent.
The agent must receive all context needed to complete their sub-task.

ORIGINAL TASK: {original_task}
SUB-TASK: {sub_task_description}
AGENT TYPE: {agent_type}
DEPENDENCIES COMPLETED: {completed_context}

Write a detailed brief with:
1. Clear step-by-step instructions
2. Specific constraints the output must satisfy
3. Expected output format (JSON schema)
4. Any relevant context from completed dependencies

Return JSON:
{{
  "instructions": "Detailed instructions for the agent",
  "constraints": ["constraint 1", "constraint 2"],
  "expected_output_schema": {{"key": "type_description"}},
  "allowed_tools": ["tool1", "tool2"]
}}
"""


class BriefWriter:
    """
    Generates structured AgentBriefs for specialist dispatch.

    Uses a large model for brief writing — context fidelity matters.
    A vague brief leads to vague output.
    """

    def __init__(self, model_router: ModelRouter | None = None) -> None:
        self.model_router = model_router or ModelRouter()

    async def write_brief(
        self,
        sub_task: SubTask,
        original_task: str,
        task_id: str,
        completed_results: dict[str, str] | None = None,
        crystals: list[str] | None = None,
    ) -> AgentBrief:
        """
        Write a structured brief for a specialist agent.

        Args:
            sub_task: The sub-task to write a brief for
            original_task: The full original task description
            task_id: Parent task ID
            completed_results: Results from completed dependency tasks
            crystals: Relevant crystals to inject

        Returns:
            Complete AgentBrief ready for dispatch
        """
        completed_results = completed_results or {}
        crystals = crystals or []

        llm = self.model_router.get_client(OperationType.BRIEF_WRITING)

        # Build context from completed dependencies
        completed_context = "\n".join(
            f"[{tid}]: {result[:200]}"
            for tid, result in completed_results.items()
        ) or "No prior results"

        prompt = BRIEF_WRITING_PROMPT.format(
            original_task=original_task,
            sub_task_description=sub_task.description,
            agent_type=sub_task.assigned_agent.value,
            completed_context=completed_context,
        )

        result = await llm.complete(
            prompt=prompt,
            system_prompt="You are a brief writer. Return valid JSON only.",
            temperature=0.0,
        )

        try:
            data = result.parse_json()
            return self._build_brief(
                sub_task=sub_task,
                task_id=task_id,
                data=data,
                crystals=crystals,
                completed_results=completed_results,
            )
        except Exception as e:
            logger.warning(f"Failed to parse brief: {e}. Creating basic brief.")
            return self._build_basic_brief(sub_task, task_id, crystals)

    def _build_brief(
        self,
        sub_task: SubTask,
        task_id: str,
        data: dict[str, Any],
        crystals: list[str],
        completed_results: dict[str, str],
    ) -> AgentBrief:
        """Build a full AgentBrief from parsed LLM output."""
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

        return AgentBrief(
            task_id=task_id,
            sub_task_id=sub_task.id,
            agent_type=sub_task.assigned_agent,
            instructions=data.get("instructions", sub_task.description),
            expected_output_schema=data.get("expected_output_schema", {}),
            constraints=data.get("constraints", []),
            zone_a=ZoneAContent(
                crystals=crystals,
                task_description=sub_task.description,
            ),
            zone_b=zone_b_chunks,
            deadline_tokens=sub_task.deadline_tokens,
            allowed_tools=data.get("allowed_tools", []),
            risk_budget=sub_task.risk_level,
            accuracy_profile=sub_task.accuracy_profile,
            requires_executable_grounding=sub_task.requires_executable_grounding,
        )

    def _build_basic_brief(
        self,
        sub_task: SubTask,
        task_id: str,
        crystals: list[str],
    ) -> AgentBrief:
        """Create a basic brief as fallback."""
        return AgentBrief(
            task_id=task_id,
            sub_task_id=sub_task.id,
            agent_type=sub_task.assigned_agent,
            instructions=sub_task.description,
            zone_a=ZoneAContent(
                crystals=crystals,
                task_description=sub_task.description,
            ),
            deadline_tokens=sub_task.deadline_tokens,
            risk_budget=sub_task.risk_level,
        )
