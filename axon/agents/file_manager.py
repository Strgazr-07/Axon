"""
FileManagerAgent — file operations specialist.

Handles file reading, writing, searching, and organization.
Operates with a smaller context (8K) since file ops are focused.
"""

from __future__ import annotations

from axon.agents.base import BaseAgent
from axon.protocol.brief import AgentType, OutputType


class FileManagerAgent(BaseAgent):
    """
    Specialist agent for file operations.

    Default model: Small (Haiku / GPT-4o-mini)
    Max context: 8K tokens
    Tools: file_system
    """

    name = "FileManagerAgent"
    description = "Read, write, search, and organize files. Map dependencies and project structure."
    agent_type = AgentType.FILE_MANAGER
    allowed_tools = ["file_system"]
    default_model = "claude-haiku-4-5"
    max_context = 8_000

    def _get_output_type(self) -> OutputType:
        return OutputType.FILE_WRITE

    def _build_system_prompt(self, brief) -> str:
        """Enhanced system prompt for file operations."""
        base = super()._build_system_prompt(brief)
        return (
            f"{base}\n\n"
            "## File Operation Guidelines\n"
            "- Always verify file paths before operations\n"
            "- Report file existence/absence clearly\n"
            "- When mapping dependencies, include file sizes and types\n"
            "- Use relative paths from the project root where possible\n"
            "- Return structured output with file lists and metadata\n"
        )
