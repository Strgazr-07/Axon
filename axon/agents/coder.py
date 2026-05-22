"""
CoderAgent — code writing, editing, and refactoring specialist.

Handles all code generation tasks. Outputs code that can be
verified through executable grounding (Layer 2).
"""

from __future__ import annotations

from axon.agents.base import BaseAgent
from axon.protocol.brief import AgentType, OutputType


class CoderAgent(BaseAgent):
    """
    Specialist agent for writing, editing, and refactoring code.

    Default model: Small (Haiku / GPT-4o-mini)
    Max context: 16K tokens
    Tools: file_system, code_runner
    """

    name = "CoderAgent"
    description = "Write, edit, and refactor code. Produce clean, tested, idiomatic code."
    agent_type = AgentType.CODER
    allowed_tools = ["file_system", "code_runner"]
    default_model = "claude-haiku-4-5"
    max_context = 16_000

    def _get_output_type(self) -> OutputType:
        return OutputType.CODE

    def _build_system_prompt(self, brief) -> str:
        """Enhanced system prompt for coding tasks."""
        base = super()._build_system_prompt(brief)
        return (
            f"{base}\n\n"
            "## Coding Guidelines\n"
            "- Write clean, idiomatic code following the project's conventions\n"
            "- Include type hints for all function signatures\n"
            "- Add docstrings to all public functions and classes\n"
            "- Handle edge cases and error conditions\n"
            "- If tests exist, ensure they pass after your changes\n"
            "- Return ONLY the code in the <execute> section\n"
        )
