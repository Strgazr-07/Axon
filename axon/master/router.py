"""
Agent Router — assigns sub-tasks to specialist agent instances.

Maps AgentType enums to concrete agent instances and manages
the agent pool lifecycle.
"""

from __future__ import annotations

import logging

from axon.agents.base import BaseAgent
from axon.agents.coder import CoderAgent
from axon.agents.file_manager import FileManagerAgent
from axon.agents.validator import ValidatorAgent
from axon.agents.researcher import ResearcherAgent
from axon.llm.router import ModelRouter
from axon.protocol.brief import AgentBrief, AgentResult, AgentType

logger = logging.getLogger(__name__)


class AgentRouter:
    """
    Routes sub-tasks to the appropriate specialist agent.

    Manages the agent pool — creates and caches agent instances.
    Custom agents can be registered via register_agent().
    """

    def __init__(self, model_router: ModelRouter | None = None) -> None:
        self.model_router = model_router or ModelRouter()
        self._agents: dict[AgentType, BaseAgent] = {}
        self._custom_agents: dict[str, BaseAgent] = {}

        # Register default agents
        self._register_defaults()

    def _register_defaults(self) -> None:
        """Register the core specialist agents."""
        self._agents[AgentType.CODER] = CoderAgent(model_router=self.model_router)
        self._agents[AgentType.FILE_MANAGER] = FileManagerAgent(model_router=self.model_router)
        self._agents[AgentType.VALIDATOR] = ValidatorAgent(model_router=self.model_router)
        self._agents[AgentType.RESEARCHER] = ResearcherAgent(model_router=self.model_router)

    def get_agent(self, agent_type: AgentType) -> BaseAgent:
        """Get the agent instance for a given type."""
        agent = self._agents.get(agent_type)
        if agent is None:
            raise ValueError(
                f"No agent registered for type '{agent_type.value}'. "
                f"Available: {[t.value for t in self._agents.keys()]}"
            )
        return agent

    async def dispatch(self, brief: AgentBrief) -> AgentResult:
        """
        Dispatch a brief to the appropriate agent.

        Args:
            brief: The agent brief to execute

        Returns:
            AgentResult from the specialist agent
        """
        agent = self.get_agent(brief.agent_type)
        logger.info(
            f"Dispatching {brief.sub_task_id} → {agent.name} "
            f"(budget: {brief.deadline_tokens} tokens)"
        )
        return await agent.execute(brief)

    def register_agent(self, agent_type: AgentType, agent: BaseAgent) -> None:
        """Register a custom agent for a given type."""
        self._agents[agent_type] = agent
        logger.info(f"Registered custom agent: {agent.name} for {agent_type.value}")

    @property
    def available_agents(self) -> list[AgentType]:
        """List all available agent types."""
        return list(self._agents.keys())
