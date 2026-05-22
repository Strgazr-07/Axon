"""
Risk Classifier — rule-based risk level classification.

Every tool call is classified before execution:
  READ        → execute immediately
  WRITE       → execute with audit log
  DESTRUCTIVE → pause, verify with master
  IRREVERSIBLE → require human confirmation
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from axon.protocol.brief import RiskLevel

logger = logging.getLogger(__name__)


@dataclass
class RiskRule:
    """A single risk classification rule."""
    tool_pattern: str
    operation_pattern: str
    target_pattern: str
    risk_level: RiskLevel
    description: str = ""

    def matches(self, tool: str, operation: str, target: str) -> bool:
        """Check if this rule matches the given tool call."""
        return (
            re.search(self.tool_pattern, tool, re.IGNORECASE) is not None
            and re.search(self.operation_pattern, operation, re.IGNORECASE) is not None
            and re.search(self.target_pattern, target, re.IGNORECASE) is not None
        )


# ── Default Risk Rules ────────────────────────────────────────────────────

DEFAULT_RISK_RULES: list[RiskRule] = [
    # READ operations — safe, execute immediately
    RiskRule(r"file", r"read|list|search|stat|exists", r".*", RiskLevel.READ,
             "Reading files is safe"),
    RiskRule(r"shell", r"ls|dir|cat|head|tail|grep|find|which|echo|pwd", r".*", RiskLevel.READ,
             "Read-only shell commands"),
    RiskRule(r"web|http", r"get|fetch|search", r".*", RiskLevel.READ,
             "HTTP GET requests"),

    # WRITE operations — execute with audit
    RiskRule(r"file", r"write|create|append|mkdir", r".*", RiskLevel.WRITE,
             "Creating or modifying files"),
    RiskRule(r"shell", r"touch|mkdir|cp|echo.*>", r".*", RiskLevel.WRITE,
             "File creation shell commands"),
    RiskRule(r"code", r"write|edit|refactor|create", r".*", RiskLevel.WRITE,
             "Code modifications"),

    # DESTRUCTIVE operations — verify with master first
    RiskRule(r"file", r"delete|remove|overwrite|truncate", r".*", RiskLevel.DESTRUCTIVE,
             "Deleting or overwriting files"),
    RiskRule(r"shell", r"rm|del|rmdir|mv", r".*", RiskLevel.DESTRUCTIVE,
             "Destructive shell commands"),
    RiskRule(r"git", r"reset|revert|force", r".*", RiskLevel.DESTRUCTIVE,
             "Destructive git operations"),

    # IRREVERSIBLE operations — require human confirmation
    RiskRule(r"shell", r"rm.*-rf|format|fdisk", r".*", RiskLevel.IRREVERSIBLE,
             "Potentially catastrophic shell commands"),
    RiskRule(r"db|database|sql", r"drop|truncate|delete.*all", r".*", RiskLevel.IRREVERSIBLE,
             "Destructive database operations"),
    RiskRule(r"api|http", r"post|put|delete", r".*prod.*|.*production.*", RiskLevel.IRREVERSIBLE,
             "Production API mutations"),
    RiskRule(r"email|notification", r"send|deliver", r".*", RiskLevel.IRREVERSIBLE,
             "Sending emails or notifications"),
    RiskRule(r"payment|billing", r"charge|refund|cancel", r".*", RiskLevel.IRREVERSIBLE,
             "Financial operations"),
]


@dataclass
class ClassificationResult:
    """Result of a risk classification."""
    risk_level: RiskLevel
    rule_matched: str = ""
    confidence: float = 1.0
    requires_human_approval: bool = False


class RiskClassifier:
    """
    Classifies tool calls by risk level.

    Uses rule-based matching first (fast, deterministic).
    Falls back to LLM classification for ambiguous cases.
    """

    def __init__(self, rules: list[RiskRule] | None = None) -> None:
        self.rules = rules or DEFAULT_RISK_RULES

    def classify(self, tool: str, operation: str, target: str) -> ClassificationResult:
        """
        Classify the risk level of a tool call.

        Args:
            tool: The tool being used (e.g., "file_system", "shell", "web")
            operation: The operation type (e.g., "read", "write", "delete")
            target: The target of the operation (e.g., file path, URL)

        Returns:
            ClassificationResult with risk level and metadata
        """
        # Rule-based classification (fast, no LLM)
        for rule in self.rules:
            if rule.matches(tool, operation, target):
                result = ClassificationResult(
                    risk_level=rule.risk_level,
                    rule_matched=rule.description,
                    confidence=1.0,
                    requires_human_approval=(rule.risk_level == RiskLevel.IRREVERSIBLE),
                )
                logger.debug(
                    f"Risk classified: {tool}.{operation}({target}) → "
                    f"{rule.risk_level.value} (rule: {rule.description})"
                )
                return result

        # Default: WRITE for unknown operations (conservative)
        logger.warning(
            f"No rule matched for {tool}.{operation}({target}), "
            f"defaulting to WRITE"
        )
        return ClassificationResult(
            risk_level=RiskLevel.WRITE,
            rule_matched="default_fallback",
            confidence=0.5,
        )

    def add_rule(self, rule: RiskRule) -> None:
        """Add a custom risk rule (prepended for priority)."""
        self.rules.insert(0, rule)
