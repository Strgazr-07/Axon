"""
Role Registry — v0.5 prompt-based routing.

Every "agent" in v0.5 is: same model + role-specific system prompt + tool config.
The RoleRegistry manages role configurations and dispatches calls to the single model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from axon.accuracy.profiles import AccuracyProfileLevel
from axon.llm.client import CompletionResult
from axon.llm.router import ModelClient
from axon.protocol.brief import (
    AgentBrief,
    AgentResult,
    AgentType,
    OutputType,
    TaskStatus,
)

logger = logging.getLogger(__name__)

# Directory containing role prompt .txt files
PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass
class RoleConfig:
    """Configuration for a single role."""

    name: str
    system_prompt: str
    allowed_tools: list[str] = field(default_factory=list)
    max_context_tokens: int = 16_000
    default_accuracy_profile: str = "fast"
    output_type: OutputType = OutputType.REASONING

    @classmethod
    def from_prompt_file(
        cls,
        name: str,
        *,
        allowed_tools: list[str] | None = None,
        max_context_tokens: int = 16_000,
        default_accuracy_profile: str = "fast",
        output_type: OutputType = OutputType.REASONING,
    ) -> "RoleConfig":
        """Load a role config from a prompt text file."""
        prompt_path = PROMPTS_DIR / f"{name}.txt"
        if prompt_path.exists():
            system_prompt = prompt_path.read_text(encoding="utf-8").strip()
        else:
            system_prompt = f"You are a {name} specialist. Complete the assigned task."
            logger.warning(f"Prompt file not found for role '{name}', using default prompt.")
        return cls(
            name=name,
            system_prompt=system_prompt,
            allowed_tools=allowed_tools or [],
            max_context_tokens=max_context_tokens,
            default_accuracy_profile=default_accuracy_profile,
            output_type=output_type,
        )


# Forced Chain-of-Thought reasoning schema injected into every role call
COT_SCHEMA = (
    "\n\nYou MUST complete ALL of the following sections before producing your output:\n\n"
    "<understand>\nRestate the task in your own words. What exactly is being asked?\n</understand>\n\n"
    "<constraints>\nList every constraint the correct output must satisfy.\n</constraints>\n\n"
    "<approach>\nStep-by-step plan. What will you do, in what order, and why?\n</approach>\n\n"
    "<risks>\nEdge cases and potential issues.\n</risks>\n\n"
    "<execute>\nYour actual output (code, analysis, result) here.\n</execute>\n\n"
    "<verify>\nDoes your output satisfy all constraints?\n</verify>\n"
)

# Compact version for the user turn
COT_INSTRUCTION = (
    "\n\nIMPORTANT: Structure your response using these XML tags:\n"
    "<understand>...</understand>\n"
    "<constraints>...</constraints>\n"
    "<approach>...</approach>\n"
    "<risks>...</risks>\n"
    "<execute>YOUR ACTUAL OUTPUT HERE</execute>\n"
    "<verify>...</verify>\n"
)


class RoleRegistry:
    """
    Manages role configurations and dispatches calls to the single model.

    v0.5 architecture: one model, many roles. Each role is a system prompt
    plus a tool configuration. The registry handles dispatch, CoT enforcement,
    and output parsing.
    """

    def __init__(self, model: ModelClient) -> None:
        self.model = model
        self._roles: dict[str, RoleConfig] = {}
        self._register_defaults()

    def register(self, name: str, config: RoleConfig) -> None:
        """Register a role configuration."""
        self._roles[name] = config
        logger.debug(f"Registered role: {name}")

    def get_config(self, role_name: str) -> RoleConfig:
        """Get the RoleConfig for a role name."""
        if role_name not in self._roles:
            raise ValueError(
                f"Unknown role: '{role_name}'. "
                f"Available: {list(self._roles.keys())}"
            )
        return self._roles[role_name]

    async def call(
        self,
        role_name: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        inject_cot: bool = True,
    ) -> CompletionResult:
        """
        Call the model with a role-specific configuration.

        Args:
            role_name: Which role to use
            prompt: The task/instruction prompt
            temperature: Sampling temperature
            max_tokens: Override max tokens (uses role default if None)
            response_format: Optional structured output format
            inject_cot: Whether to inject CoT schema (default True)

        Returns:
            CompletionResult from the model
        """
        config = self.get_config(role_name)

        # Build system prompt with CoT schema
        system = config.system_prompt
        if inject_cot and role_name != "planner":
            system = system + COT_SCHEMA

        # Build full prompt with CoT instruction in user turn
        full_prompt = prompt
        if inject_cot and role_name != "planner":
            full_prompt = prompt + COT_INSTRUCTION

        result = await self.model.call(
            prompt=full_prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens or min(config.max_context_tokens, 4096),
            response_format=response_format,
        )
        return result

    async def call_agent(
        self,
        brief: AgentBrief,
    ) -> AgentResult:
        """
        Execute an agent brief through the role registry.

        Maps AgentType to role name and handles the full execution flow.
        """
        import re
        import time

        role_name = self._agent_type_to_role(brief.agent_type)
        config = self.get_config(role_name)

        # Build contextual prompt from brief
        prompt_parts = [
            f"## Task\n{brief.instructions}",
        ]
        if brief.constraints:
            prompt_parts.append(
                "## Constraints\n" + "\n".join(f"- {c}" for c in brief.constraints)
            )
        if brief.zone_b:
            for chunk in brief.zone_b:
                prompt_parts.append(f"## Context\n{chunk.content}")

        prompt = "\n\n".join(prompt_parts)

        start = time.time()
        try:
            result = await self.call(
                role_name=role_name,
                prompt=prompt,
                max_tokens=brief.deadline_tokens,
            )

            # Extract output from <execute> tags if present
            output = result.content
            execute_match = re.search(
                r"<execute>(.*?)</execute>", output, re.DOTALL
            )
            if execute_match:
                output = execute_match.group(1).strip()

            elapsed = (time.time() - start) * 1000
            return AgentResult(
                task_id=brief.task_id,
                sub_task_id=brief.sub_task_id,
                agent_type=brief.agent_type,
                status=TaskStatus.COMPLETED,
                output=output,
                output_type=config.output_type,
                tokens_used=result.total_tokens,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                cost_usd=result.cost_usd,
                wall_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            logger.error(f"Role '{role_name}' execution failed: {e}")
            return AgentResult(
                task_id=brief.task_id,
                sub_task_id=brief.sub_task_id,
                agent_type=brief.agent_type,
                status=TaskStatus.FAILED,
                error_message=str(e),
                wall_time_ms=elapsed,
            )

    @property
    def available_roles(self) -> list[str]:
        """List all registered role names."""
        return list(self._roles.keys())

    def _register_defaults(self) -> None:
        """Register all default roles from prompt files."""
        defaults = [
            ("planner", [], 16_000, "fast", OutputType.REASONING),
            ("coder", ["file_system", "code_runner"], 16_000, "fast", OutputType.CODE),
            ("researcher", ["web_search", "web_fetch"], 16_000, "fast", OutputType.RESEARCH),
            ("file_manager", ["file_system"], 8_000, "fast", OutputType.FILE_WRITE),
            ("validator", ["code_runner", "test_runner"], 8_000, "fast", OutputType.CODE),
            ("browser", ["browser"], 16_000, "fast", OutputType.REASONING),
            ("shell", ["shell"], 4_000, "fast", OutputType.SHELL_COMMAND),
            ("data", ["code_runner"], 16_000, "fast", OutputType.CODE),
            ("challenger", [], 8_000, "fast", OutputType.REASONING),
            ("judge", [], 8_000, "fast", OutputType.REASONING),
            ("verifier", [], 8_000, "fast", OutputType.REASONING),
        ]
        for name, tools, ctx, acc, out_type in defaults:
            config = RoleConfig.from_prompt_file(
                name,
                allowed_tools=tools,
                max_context_tokens=ctx,
                default_accuracy_profile=acc,
                output_type=out_type,
            )
            self.register(name, config)

    @staticmethod
    def _agent_type_to_role(agent_type: AgentType) -> str:
        """Map AgentType enum to role name string."""
        mapping = {
            AgentType.CODER: "coder",
            AgentType.RESEARCHER: "researcher",
            AgentType.FILE_MANAGER: "file_manager",
            AgentType.VALIDATOR: "validator",
            AgentType.BROWSER: "browser",
            AgentType.SHELL: "shell",
            AgentType.DATA: "data",
            AgentType.CHALLENGER: "challenger",
            AgentType.JUDGE: "judge",
        }
        return mapping.get(agent_type, "coder")
