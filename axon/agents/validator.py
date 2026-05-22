"""
ValidatorAgent — test running and verification specialist.

Runs tests, lint, and type-check operations. Reports pass/fail
with detailed failure traces for debugging.
"""

from __future__ import annotations

from axon.agents.base import BaseAgent
from axon.protocol.brief import AgentType, OutputType


class ValidatorAgent(BaseAgent):
    """
    Specialist agent for validation and testing.

    Default model: Small (Haiku / GPT-4o-mini)
    Max context: 8K tokens
    Tools: code_runner, test_runner
    """

    name = "ValidatorAgent"
    description = "Run tests, lint, type-check, and verify code correctness."
    agent_type = AgentType.VALIDATOR
    allowed_tools = ["code_runner", "test_runner"]
    default_model = "claude-haiku-4-5"
    max_context = 8_000

    def _get_output_type(self) -> OutputType:
        return OutputType.REASONING

    def _build_system_prompt(self, brief) -> str:
        """Enhanced system prompt for validation tasks."""
        base = super()._build_system_prompt(brief)
        return (
            f"{base}\n\n"
            "## Validation Guidelines\n"
            "- Write tests using ONLY Python standard library.\n"
            "- Do NOT import: pylint, mypy, pytest, or any third-party packages.\n"
            "- Use only: unittest, re, json, os, sys, string, collections.\n"
            "- Run ALL relevant tests, not just the ones you think will pass\n"
            "- Report the complete test output (pass count, fail count, errors)\n"
            "- For failures, include the full error trace\n"
            "- Check for regressions — tests that previously passed should still pass\n"
            "- Return a structured pass/fail report\n"
        )
