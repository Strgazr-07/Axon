"""
BaseAgent — abstract agent with zone enforcement and CoT.

Every specialist agent inherits from BaseAgent and gets:
- Zone-aware context enforcement (hard ceiling)
- Forced Chain-of-Thought reasoning
- Token budget tracking
- Escalation on budget exceeded
"""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod

from axon.context.schemas import ContextChunk
from axon.context.zone_manager import ZoneAwareContext
from axon.llm.client import LLMClient
from axon.llm.router import ModelRouter, OperationType
from axon.protocol.brief import (
    AgentBrief,
    AgentResult,
    AgentType,
    OutputType,
    TaskStatus,
)

logger = logging.getLogger(__name__)


# ── Forced CoT Reasoning Schema ──────────────────────────────────────────────

REASONING_SCHEMA = """
CRITICAL: You MUST structure your ENTIRE response using these XML tags.
Do NOT write anything outside these tags.
Do NOT use markdown headers instead of XML tags.

<understand>
Restate the task in your own words. What exactly is being asked?
</understand>

<constraints>
List every constraint the correct output must satisfy.
What are the acceptance criteria?
</constraints>

<approach>
Step-by-step plan. What will you do, in what order, and why?
</approach>

<risks>
What could go wrong? What edge cases exist?
What assumptions are you making that could be wrong?
</risks>

<execute>
Your actual output goes here. Code, analysis, or result.
</execute>

<verify>
Check your output against each constraint you listed.
Does it satisfy all of them? If not, what needs to change?
</verify>
"""

COT_USER_SCHEMA = (
    "IMPORTANT: Structure your ENTIRE response using these XML tags.\n"
    "Do not write anything outside these tags.\n"
    "Do not use markdown headers. Use ONLY these XML tags:\n\n"
    "<understand>\nWhat exactly is being asked?\n</understand>\n\n"
    "<constraints>\nWhat must be true about the correct output?\n</constraints>\n\n"
    "<approach>\nStep-by-step plan.\n</approach>\n\n"
    "<risks>\nEdge cases and potential issues.\n</risks>\n\n"
    "<execute>\nYour actual output (code, analysis, result) here.\n</execute>\n\n"
    "<verify>\nDoes your output satisfy all constraints?\n</verify>\n"
)


class BaseAgent(ABC):
    """
    Abstract base class for all axon specialist agents.

    Every agent enforces:
    - Zone-aware context (16K ceiling for specialists, 20K for master)
    - Forced Chain-of-Thought reasoning
    - Token budget tracking with escalation
    """

    # Subclass must override these
    name: str = "base"
    description: str = "Base agent"
    agent_type: AgentType = AgentType.CODER
    allowed_tools: list[str] = []
    default_model: str = "claude-haiku-4-5"
    max_context: int = 16_000  # Hard ceiling for specialists

    def __init__(
        self,
        model_router: ModelRouter | None = None,
        zone_context: ZoneAwareContext | None = None,
    ) -> None:
        self.model_router = model_router or ModelRouter()
        self.zone_context = zone_context or ZoneAwareContext(
            total_ceiling=self.max_context,
            zone_a_budget=2_000,
            zone_b_budget=self.max_context - 3_000,
            zone_c_budget=1_000,
        )
        self._tokens_used = 0

    async def execute(self, brief: AgentBrief) -> AgentResult:
        """
        Execute a task from an agent brief.

        This method handles:
        1. Building zone-aware context
        2. Enforcing Forced CoT
        3. Calling the LLM
        4. Tracking tokens
        5. Returning structured result
        """
        start_time = time.time()

        try:
            # Build zone-aware context
            system_prompt = self._build_system_prompt(brief)
            crystals = brief.zone_a.crystals if brief.zone_a else []
            zone_b_chunks = [
                ContextChunk(
                    content=chunk.content,
                    token_count=chunk.token_count,
                    relevance_score=chunk.relevance_score,
                    recency_score=chunk.recency_score,
                    importance_score=chunk.importance_score,
                    source=chunk.source,
                )
                for chunk in brief.zone_b
            ]

            # Build the instruction with Forced CoT embedded in user turn
            instruction = self._build_instruction(brief)

            # Build context packet
            context_packet = self.zone_context.build_context(
                system_prompt=system_prompt,
                crystals=crystals,
                task_description=brief.instructions,
                zone_b_chunks=zone_b_chunks,
                current_moment=instruction,
            )

            # Get the appropriate LLM client
            llm = self.model_router.get_client(OperationType.AGENT_EXECUTION)

            # Make the LLM call
            result = await llm.complete(
                prompt=context_packet.render_full_prompt(),
                system_prompt=system_prompt,
                max_tokens=brief.deadline_tokens,
            )

            self._tokens_used += result.total_tokens

            # Check budget
            if result.total_tokens > brief.deadline_tokens:
                logger.warning(
                    f"Agent {self.name} exceeded token budget: "
                    f"{result.total_tokens} > {brief.deadline_tokens}"
                )

            # Parse the response
            output_type = self._get_output_type()
            output = self._parse_output(result.content, output_type)
            reasoning_trace = self._extract_reasoning_trace(result.content)

            elapsed_ms = (time.time() - start_time) * 1000

            return AgentResult(
                task_id=brief.task_id,
                sub_task_id=brief.sub_task_id,
                agent_type=brief.agent_type,
                status=TaskStatus.COMPLETED,
                output=output,
                output_type=output_type,
                tokens_used=result.total_tokens,
                cost_usd=result.cost_usd,
                wall_time_ms=elapsed_ms,
                reasoning_trace=reasoning_trace,
            )

        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            logger.error(f"Agent {self.name} failed: {e}")
            return AgentResult(
                task_id=brief.task_id,
                sub_task_id=brief.sub_task_id,
                agent_type=brief.agent_type,
                status=TaskStatus.FAILED,
                error_message=str(e),
                wall_time_ms=elapsed_ms,
            )

    def _build_system_prompt(self, brief: AgentBrief) -> str:
        """Build the agent-specific system prompt."""
        return (
            f"You are {self.name}, a specialist agent in the axon system.\n"
            f"Role: {self.description}\n"
            f"Allowed tools: {', '.join(self.allowed_tools) or 'reasoning only'}\n\n"
            f"You MUST follow the structured reasoning format below.\n"
            f"Complete ALL sections before giving your final output.\n"
            f"{REASONING_SCHEMA}"
        )

    def _build_instruction(self, brief: AgentBrief) -> str:
        """
        Build the task instruction with CoT schema embedded in the user turn.

        Llama models follow user-turn formatting instructions more reliably
        than system prompt instructions — so the CoT schema appears in BOTH
        places to maximise compliance.
        """
        parts = []

        # CoT schema in user turn — models obey this more reliably than system prompt
        parts.append(COT_USER_SCHEMA)

        # The actual task
        parts.append(f"## Your Task\n{brief.instructions}")

        if brief.constraints:
            parts.append(
                "## Constraints\n" + "\n".join(f"- {c}" for c in brief.constraints)
            )

        if brief.expected_output_schema:
            parts.append(
                "## Expected Output Format\n"
                f"```json\n{json.dumps(brief.expected_output_schema, indent=2)}\n```"
            )

        parts.append(
            "Remember: wrap your ENTIRE response in the XML tags above. "
            "Start with <understand> and end with </verify>."
        )

        return "\n\n".join(parts)

    def _parse_output(self, raw: str, output_type: OutputType) -> str:
        """Extract agent output with resilient fallbacks for non-compliant models."""
        execute_match = re.search(
            r"<execute>(.*?)</execute>", raw, flags=re.DOTALL | re.IGNORECASE
        )
        parsed = execute_match.group(1).strip() if execute_match else raw.strip()

        # Code agents often return fenced code instead of XML; salvage runnable code.
        if output_type == OutputType.CODE:
            return self._extract_code_output(parsed)

        return parsed

    def _extract_code_output(self, text: str) -> str:
        """Normalize code output to code-only content."""
        fence_match = re.search(
            r"```(?:python)?\s*(.*?)```",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if fence_match:
            return fence_match.group(1).strip()

        json_match = re.search(r"```json\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if json_match:
            try:
                payload = json.loads(json_match.group(1).strip())
                if isinstance(payload, dict):
                    candidate = payload.get("function_code") or payload.get("code")
                    if isinstance(candidate, str) and candidate.strip():
                        return candidate.strip()
            except json.JSONDecodeError:
                pass

        stripped = text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                payload = json.loads(stripped)
                if isinstance(payload, dict):
                    candidate = payload.get("function_code") or payload.get("code")
                    if isinstance(candidate, str) and candidate.strip():
                        return candidate.strip()
            except json.JSONDecodeError:
                pass

        return stripped

    def _extract_reasoning_trace(self, raw: str) -> dict[str, str]:
        """Extract reasoning trace from structured CoT tags."""
        trace: dict[str, str] = {}
        tags = ["understand", "constraints", "approach", "risks", "execute", "verify"]

        for tag in tags:
            open_tag = f"<{tag}>"
            close_tag = f"</{tag}>"
            if open_tag in raw and close_tag in raw:
                start = raw.index(open_tag) + len(open_tag)
                end = raw.index(close_tag)
                trace[tag] = raw[start:end].strip()

        return trace

    @abstractmethod
    def _get_output_type(self) -> OutputType:
        """Return the output type for this agent."""
        ...
