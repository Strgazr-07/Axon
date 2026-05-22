"""Adversarial plan review guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field

from axon.protocol.brief import AgentType, DependencyGraph, SubTask


@dataclass
class PlanValidationIssue:
    """Single planning issue detected before execution."""

    question: int
    issue: str
    fix: str
    severity: str = "warning"


@dataclass
class PlanValidationResult:
    """Validation result with pass/fail and suggested fixes."""

    approved: bool
    issues: list[PlanValidationIssue] = field(default_factory=list)


class PlanningGuard:
    """
    Cheap adversarial validation pass for dependency graphs.

    Mirrors architecture intent: catch dependency, completeness, assignment,
    and feasibility issues before costly execution starts.
    """

    def validate(self, graph: DependencyGraph) -> PlanValidationResult:
        issues: list[PlanValidationIssue] = []
        issues.extend(self._check_dependencies(graph))
        issues.extend(self._check_completeness(graph))
        issues.extend(self._check_agent_assignment(graph))
        issues.extend(self._check_feasibility(graph))
        return PlanValidationResult(approved=not issues, issues=issues)

    def _check_dependencies(self, graph: DependencyGraph) -> list[PlanValidationIssue]:
        issues: list[PlanValidationIssue] = []
        all_task_ids = set(graph.nodes.keys())
        for task_id, node in graph.nodes.items():
            missing = [dep for dep in node.depends_on if dep not in all_task_ids]
            if missing:
                issues.append(
                    PlanValidationIssue(
                        question=1,
                        issue=f"Task {task_id} depends on unknown tasks: {missing}",
                        fix="Remove invalid dependencies or add missing prerequisite tasks.",
                        severity="critical",
                    )
                )
        return issues

    def _check_completeness(self, graph: DependencyGraph) -> list[PlanValidationIssue]:
        issues: list[PlanValidationIssue] = []
        text = " ".join(node.description.lower() for node in graph.nodes.values())
        has_code_change = any(
            token in text for token in ["implement", "write", "refactor", "modify", "add"]
        )
        has_validation = any(
            node.assigned_agent == AgentType.VALIDATOR
            or "test" in node.description.lower()
            or "validate" in node.description.lower()
            for node in graph.nodes.values()
        )
        if has_code_change and not has_validation:
            issues.append(
                PlanValidationIssue(
                    question=2,
                    issue="Plan modifies code but has no explicit validation/test step.",
                    fix="Add a validator sub-task to run tests/lint for changed files.",
                    severity="warning",
                )
            )
        return issues

    def _check_agent_assignment(self, graph: DependencyGraph) -> list[PlanValidationIssue]:
        issues: list[PlanValidationIssue] = []
        for node in graph.nodes.values():
            recommendation = self._recommended_agent(node)
            if recommendation and recommendation != node.assigned_agent:
                issues.append(
                    PlanValidationIssue(
                        question=3,
                        issue=(
                            f"Task {node.id} may be assigned to {node.assigned_agent.value}, "
                            f"but looks better suited to {recommendation.value}."
                        ),
                        fix=f"Consider assigning {recommendation.value} for this task.",
                        severity="warning",
                    )
                )
        return issues

    def _check_feasibility(self, graph: DependencyGraph) -> list[PlanValidationIssue]:
        issues: list[PlanValidationIssue] = []
        vague_tokens = {"do this", "handle it", "improve", "make better", "fix it"}
        for node in graph.nodes.values():
            desc = node.description.strip().lower()
            if len(desc) < 24 or any(token in desc for token in vague_tokens):
                issues.append(
                    PlanValidationIssue(
                        question=4,
                        issue=f"Task {node.id} description is too vague.",
                        fix=(
                            "Rewrite with explicit output artifact, target files, "
                            "and acceptance checks."
                        ),
                        severity="warning",
                    )
                )
        return issues

    @staticmethod
    def _recommended_agent(node: SubTask) -> AgentType | None:
        text = node.description.lower()
        if any(token in text for token in ["research", "compare", "analyze", "investigate"]):
            return AgentType.RESEARCHER
        if any(token in text for token in ["test", "lint", "validate", "verify"]):
            return AgentType.VALIDATOR
        if any(token in text for token in ["file", "rename", "move", "directory"]):
            return AgentType.FILE_MANAGER
        if any(token in text for token in ["shell", "command", "terminal", "bash"]):
            return AgentType.SHELL
        if any(token in text for token in ["data", "dataset", "csv", "table"]):
            return AgentType.DATA
        if any(token in text for token in ["code", "python", "function", "class", "api"]):
            return AgentType.CODER
        return None
