"""
ResearcherAgent — information gathering and analysis specialist.
"""

from __future__ import annotations

from axon.agents.base import BaseAgent
from axon.protocol.brief import AgentType, OutputType


class ResearcherAgent(BaseAgent):

    name = "researcher"
    description = "Analyzes requirements, researches approaches, defines specifications"
    agent_type = AgentType.RESEARCHER
    allowed_tools = []
    default_model = "claude-haiku-4-5"
    max_context = 16_000

    def _get_output_type(self) -> OutputType:
        return OutputType.REASONING

    def _build_system_prompt(self, brief) -> str:
        base = super()._build_system_prompt(brief)
        return (
            f"{base}\n\n"
            "## Research Guidelines\n"
            "- Analyze requirements thoroughly before any implementation\n"
            "- Identify edge cases and constraints upfront\n"
            "- Define clear specifications for the implementation agents\n"
            "- Be concise — your output feeds directly into the next agent\n"
        )