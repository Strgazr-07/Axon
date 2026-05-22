"""
Safety Gate — main entry point for the safety layer.

Coordinates risk classification, human gates, and audit logging
for every tool call before execution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Awaitable

from axon.protocol.brief import RiskLevel
from axon.safety.classifier import ClassificationResult, RiskClassifier
from axon.safety.rollback import RollbackEngine

logger = logging.getLogger(__name__)


class HumanGatePolicy(str, Enum):
    """When to require human approval."""
    ALWAYS = "always"
    FIRST_TIME_PER_SESSION = "first_time_per_session"
    IF_OVER_THRESHOLD = "if_over_threshold"
    FIRST_SESSION_ONLY = "first_session_only"
    NEVER = "never"


# Default gate configuration from the architecture doc
HUMAN_GATE_CONFIG: dict[str, HumanGatePolicy] = {
    RiskLevel.IRREVERSIBLE: HumanGatePolicy.ALWAYS,
    RiskLevel.DESTRUCTIVE: HumanGatePolicy.FIRST_TIME_PER_SESSION,
    "high_cost_estimate": HumanGatePolicy.IF_OVER_THRESHOLD,
    "new_codebase": HumanGatePolicy.FIRST_SESSION_ONLY,
    "unknown_api": HumanGatePolicy.ALWAYS,
}


@dataclass
class GateDecision:
    """Result of a safety gate check."""
    allowed: bool
    risk_level: RiskLevel
    requires_human_approval: bool = False
    reason: str = ""
    classification: ClassificationResult | None = None


class SafetyGate:
    """
    Main safety gate — every tool call passes through here.

    Coordinates:
    1. Risk classification (rule-based)
    2. Human approval gates (policy-based)
    3. Rollback engine (snapshot management)
    """

    def __init__(
        self,
        classifier: RiskClassifier | None = None,
        rollback_engine: RollbackEngine | None = None,
        human_approval_callback: Callable[[str], Awaitable[bool]] | None = None,
        cost_threshold: float = 0.10,
    ) -> None:
        self.classifier = classifier or RiskClassifier()
        self.rollback = rollback_engine or RollbackEngine()
        self.human_approval_callback = human_approval_callback
        self.cost_threshold = cost_threshold

        # Track approvals for "first time" policies
        self._session_approvals: set[str] = set()

    async def check(
        self,
        tool: str,
        operation: str,
        target: str,
        estimated_cost: float = 0.0,
    ) -> GateDecision:
        """
        Check if a tool call should be allowed.

        Args:
            tool: Tool being used
            operation: Operation type
            target: Target of operation
            estimated_cost: Estimated cost in USD

        Returns:
            GateDecision indicating whether the call is allowed
        """
        # Step 1: Classify risk
        classification = self.classifier.classify(tool, operation, target)

        # Step 2: Determine if human approval is needed
        needs_human = self._needs_human_approval(
            classification, estimated_cost
        )

        if needs_human and classification.risk_level == RiskLevel.IRREVERSIBLE:
            if self.human_approval_callback:
                description = (
                    f"IRREVERSIBLE action: {tool}.{operation}({target})\n"
                    f"Risk: {classification.risk_level.value}\n"
                    f"Rule: {classification.rule_matched}"
                )
                approved = await self.human_approval_callback(description)
                if not approved:
                    return GateDecision(
                        allowed=False,
                        risk_level=classification.risk_level,
                        requires_human_approval=True,
                        reason="Human denied the irreversible action",
                        classification=classification,
                    )
            else:
                # No callback configured — block irreversible by default
                return GateDecision(
                    allowed=False,
                    risk_level=classification.risk_level,
                    requires_human_approval=True,
                    reason="Irreversible action requires human approval (no callback configured)",
                    classification=classification,
                )

        # Track approval
        approval_key = f"{tool}:{operation}"
        self._session_approvals.add(approval_key)

        return GateDecision(
            allowed=True,
            risk_level=classification.risk_level,
            requires_human_approval=needs_human,
            reason=f"Allowed: {classification.rule_matched}",
            classification=classification,
        )

    def _needs_human_approval(
        self,
        classification: ClassificationResult,
        estimated_cost: float,
    ) -> bool:
        """Determine if human approval is required based on policy."""
        risk = classification.risk_level

        if risk == RiskLevel.IRREVERSIBLE:
            return True

        if risk == RiskLevel.DESTRUCTIVE:
            policy = HUMAN_GATE_CONFIG.get(
                RiskLevel.DESTRUCTIVE, HumanGatePolicy.FIRST_TIME_PER_SESSION
            )
            if policy == HumanGatePolicy.ALWAYS:
                return True
            if policy == HumanGatePolicy.FIRST_TIME_PER_SESSION:
                return classification.rule_matched not in self._session_approvals

        if estimated_cost > self.cost_threshold:
            return True

        return False

    def create_snapshot(self, paths: list[str], task_id: str) -> str:
        """Create a rollback snapshot before task execution."""
        return self.rollback.snapshot(paths, task_id)

    def restore_snapshot(self, snapshot_id: str) -> None:
        """Restore filesystem to snapshot state."""
        self.rollback.restore(snapshot_id)
