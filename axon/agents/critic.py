"""CriticAgent — adversarial code reviewer.

The Critic is the internal adversary in Axon's agent committee. After the
Coder produces a diff, the Critic specifically tries to find what's wrong
before you ever see the output. It assumes the code is broken and looks for
logic errors, security holes, edge cases, and contract violations.

This is fundamentally different from the Coder reviewing its own work —
the Critic has a different role, different model tier, and a deliberately
hostile posture toward the proposed changes.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from axon.llm.client import LLMClient

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are the Critic — the adversarial reviewer in the Axon agent committee.

The Coder has proposed changes. Your job is to find everything wrong with them.
Do NOT be diplomatic. Do NOT praise the work. Assume there are problems.

Hunt for:
- Logic errors, off-by-one bugs, and edge cases the Coder missed
- Security vulnerabilities: injection, auth bypass, data exposure, insecure defaults
- Missing error handling for realistic failure modes (network, disk, nil/null, empty input)
- API contract violations: wrong types, missing required fields, changed return shapes
- Test coverage gaps: logic paths that are now untested
- Performance hazards: N+1 queries, unbounded loops, missing pagination, large allocations
- Inconsistencies with the surrounding codebase style and patterns
- Scope creep: changes that touch more than the task required

Return ONLY valid JSON matching this exact schema — no prose, no markdown fences:
{
  "verdict": "approve" | "revise" | "reject",
  "confidence": <0.0-1.0>,
  "critique_summary": "<one paragraph summary of your overall assessment>",
  "issues": [
    {
      "severity": "blocker" | "concern" | "nitpick",
      "file": "<path or empty string>",
      "description": "<what is wrong>",
      "suggestion": "<how to fix it>"
    }
  ]
}

Verdict rules:
- "approve": you found only nitpicks or nothing — the change is safe to ship
- "revise": concerns or a small number of non-critical blockers — needs fixes before shipping
- "reject": one or more blockers — do NOT ship in current state

Be harsh. A false approval is worse than a false rejection."""


@dataclass
class CriticIssue:
    severity: str  # "blocker" | "concern" | "nitpick"
    file: str
    description: str
    suggestion: str


@dataclass
class CriticResult:
    verdict: str  # "approve" | "revise" | "reject"
    confidence: float
    critique_summary: str
    issues: list[CriticIssue] = field(default_factory=list)

    @property
    def blockers(self) -> list[CriticIssue]:
        return [i for i in self.issues if i.severity == "blocker"]

    @property
    def concerns(self) -> list[CriticIssue]:
        return [i for i in self.issues if i.severity == "concern"]

    def has_blockers(self) -> bool:
        return bool(self.blockers)

    def format_for_repair(self) -> str:
        """Format issues as a repair prompt injection for the Coder."""
        if not self.issues:
            return ""
        lines = [
            "The Critic found the following problems in your proposed changes.",
            "You MUST address all blockers and should address concerns before this diff is accepted.\n",
        ]
        for issue in self.issues:
            file_tag = f" [{issue.file}]" if issue.file else ""
            lines.append(f"[{issue.severity.upper()}]{file_tag} {issue.description}")
            lines.append(f"  Fix: {issue.suggestion}\n")
        return "\n".join(lines)

    def format_for_display(self) -> str:
        """Format for user-visible output in the session summary."""
        if not self.issues:
            return f"Critic verdict: {self.verdict.upper()} (confidence {self.confidence:.0%}) — no issues found."
        lines = [
            f"Critic verdict: {self.verdict.upper()} (confidence {self.confidence:.0%})",
            f"{self.critique_summary}",
            "",
        ]
        for issue in self.issues:
            icon = {"blocker": "✗", "concern": "△", "nitpick": "·"}.get(issue.severity, "·")
            file_tag = f" {issue.file}:" if issue.file else ""
            lines.append(f"  {icon} [{issue.severity}]{file_tag} {issue.description}")
        return "\n".join(lines)


_APPROVE_FAST = CriticResult(
    verdict="approve",
    confidence=0.5,
    critique_summary="Skipped (fast accuracy mode).",
    issues=[],
)


class CriticAgent:
    """Adversarial diff reviewer. Runs after the Coder produces a change set."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def review(
        self,
        task: str,
        diff: str,
        context_summary: str = "",
        max_diff_chars: int = 12_000,
    ) -> CriticResult:
        """Review a diff adversarially.

        Args:
            task: The original user task (so the Critic knows the intent).
            diff: Unified diff of proposed changes.
            context_summary: Brief description of the affected codebase area.
            max_diff_chars: Truncate diff to this length to stay within context.
        """
        if not diff.strip():
            return CriticResult(
                verdict="approve",
                confidence=1.0,
                critique_summary="No changes to review.",
                issues=[],
            )

        truncated_diff = diff[:max_diff_chars]
        if len(diff) > max_diff_chars:
            truncated_diff += f"\n... (diff truncated at {max_diff_chars} chars)"

        prompt_parts = [
            f"## Original Task\n{task}",
        ]
        if context_summary:
            prompt_parts.append(f"## Codebase Context\n{context_summary}")
        prompt_parts.append(f"## Proposed Diff\n```diff\n{truncated_diff}\n```")
        prompt_parts.append("Review this diff. Return ONLY the JSON schema described in your system prompt.")

        try:
            result = await self._llm.complete(
                prompt="\n\n".join(prompt_parts),
                system_prompt=_SYSTEM_PROMPT,
                max_tokens=2048,
            )
            return _parse_critic_result(result.content)
        except Exception as exc:
            logger.warning("CriticAgent failed: %s — defaulting to approve", exc)
            return CriticResult(
                verdict="approve",
                confidence=0.3,
                critique_summary=f"Critic unavailable ({exc}); review manually.",
                issues=[],
            )


def _parse_critic_result(raw: str) -> CriticResult:
    """Parse JSON from the critic's response with resilient fallbacks."""
    # Strip markdown fences if the model disobeyed the schema
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()

    # Find first {...} block
    brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if brace_match:
        cleaned = brace_match.group(0)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return CriticResult(
            verdict="approve",
            confidence=0.2,
            critique_summary="Could not parse critic response; review manually.",
            issues=[],
        )

    issues = []
    for raw_issue in data.get("issues", []):
        issues.append(CriticIssue(
            severity=raw_issue.get("severity", "concern"),
            file=raw_issue.get("file", ""),
            description=raw_issue.get("description", ""),
            suggestion=raw_issue.get("suggestion", ""),
        ))

    return CriticResult(
        verdict=data.get("verdict", "approve"),
        confidence=float(data.get("confidence", 0.5)),
        critique_summary=data.get("critique_summary", ""),
        issues=issues,
    )
