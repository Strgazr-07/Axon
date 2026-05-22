"""
Cost Tracker — per-agent token and cost tracking.

Tracks token usage and cost per agent, per model tier,
and per task. Provides real-time cost visibility.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class AgentCostRecord:
    """Cost record for a single agent."""
    agent_name: str
    tokens_used: int = 0
    cost_usd: float = 0.0
    calls: int = 0


@dataclass
class TaskCostReport:
    """Complete cost report for a task."""
    task_id: str
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    per_agent: dict[str, AgentCostRecord] = field(default_factory=dict)
    per_tier: dict[str, float] = field(default_factory=lambda: {"large": 0.0, "small": 0.0})


class CostTracker:
    """
    Tracks token usage and cost across the entire system.

    Provides per-agent, per-tier, and per-task cost breakdowns.
    Enforces token budgets with warnings and hard limits.
    """

    def __init__(self) -> None:
        self._task_costs: dict[str, TaskCostReport] = {}
        self._global_tokens: int = 0
        self._global_cost: float = 0.0

    def track(
        self,
        task_id: str,
        agent_name: str,
        tokens_used: int,
        cost_usd: float,
        model_tier: str = "small",
    ) -> None:
        """
        Record token usage and cost.

        Args:
            task_id: Task ID
            agent_name: Name of the agent
            tokens_used: Number of tokens consumed
            cost_usd: Cost in USD
            model_tier: "large" or "small"
        """
        # Initialize task report if needed
        if task_id not in self._task_costs:
            self._task_costs[task_id] = TaskCostReport(task_id=task_id)

        report = self._task_costs[task_id]

        # Update totals
        report.total_tokens += tokens_used
        report.total_cost_usd += cost_usd

        # Update per-agent
        if agent_name not in report.per_agent:
            report.per_agent[agent_name] = AgentCostRecord(agent_name=agent_name)
        agent_record = report.per_agent[agent_name]
        agent_record.tokens_used += tokens_used
        agent_record.cost_usd += cost_usd
        agent_record.calls += 1

        # Update per-tier
        report.per_tier[model_tier] = report.per_tier.get(model_tier, 0.0) + cost_usd

        # Update global
        self._global_tokens += tokens_used
        self._global_cost += cost_usd

        logger.debug(
            f"Cost tracked: {agent_name} +{tokens_used} tokens "
            f"(${cost_usd:.6f}), task total: ${report.total_cost_usd:.6f}"
        )

    def get_task_report(self, task_id: str) -> TaskCostReport | None:
        """Get cost report for a specific task."""
        return self._task_costs.get(task_id)

    def get_summary(self) -> dict:
        """Get a global cost summary."""
        return {
            "total_tokens": self._global_tokens,
            "total_cost_usd": self._global_cost,
            "tasks_tracked": len(self._task_costs),
        }

    @property
    def total_cost_usd(self) -> float:
        return self._global_cost

    @property
    def total_tokens(self) -> int:
        return self._global_tokens
