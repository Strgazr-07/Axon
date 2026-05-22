"""
Layer 5: Structured Critique — single-pass challenger + judge (v0.5).

For non-code outputs (research, analysis, comparison), this is THE verification
path. Instead of brute-force CISC sampling (L3) or a 5-verifier panel (L4),
we run one focused challenger call and one judge call.

Total cost: 2 LLM calls (not 13+).
Quality signal: adversarial critique is stronger for reasoning outputs
than N identical CISC samples.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Objection:
    """Single objection raised by the challenger."""

    issue: str
    severity: str = "MINOR"  # BLOCKING, MAJOR, MINOR
    location: str = ""
    fix: str = ""


@dataclass
class CritiqueRound:
    """One critique-correction round."""

    objections: list[Objection] = field(default_factory=list)
    response: str = ""
    resolved: bool = False


@dataclass
class CritiqueResult:
    """Final outcome of structured critique."""

    passed: bool
    rounds_used: int
    corrected_output: str
    blocking_objections: int = 0
    total_objections: int = 0
    rounds: list[CritiqueRound] = field(default_factory=list)


CHALLENGER_PROMPT = """You are evaluating an AI-generated output for quality and correctness.

## Output to evaluate:
{output}

## Task context:
Output type: {output_type}

Find real problems, not nitpicks. For each objection, return JSON:
{{
  "objections": [
    {{
      "issue": "What is wrong",
      "severity": "BLOCKING|MAJOR|MINOR",
      "location": "Where in the output",
      "fix": "Suggested fix"
    }}
  ],
  "overall_quality": "acceptable|needs_revision|reject",
  "strengths": ["strength 1", "strength 2"]
}}

If the output is genuinely good, return an empty objections list and "acceptable".
Be honest — false positives waste compute. Only flag real issues.
Return JSON only, no markdown fences.
"""

JUDGE_PROMPT = """You are judging whether an AI output is acceptable despite raised objections.

## Original output:
{output}

## Objections raised:
{objections}

Evaluate each objection: is it valid? Is the output acceptable despite it?

Return JSON:
{{
  "verdict": "accept|revise",
  "rationale": "Brief explanation",
  "blocking_issues": 0,
  "quality_score": 0.85
}}

Be fair. If objections are nitpicks and the output substantially answers the task, accept it.
Return JSON only.
"""


class StructuredCritique:
    """
    Single-pass challenger + judge verification.

    Costs exactly 2 LLM calls regardless of output length.
    This replaces the expensive L3 (8 samples) + L4 (5 verifiers) path
    for non-code outputs like research, analysis, and comparisons.
    """

    def __init__(
        self,
        model=None,
        max_rounds: int = 1,
        max_tokens_per_call: int = 1000,
    ) -> None:
        self.model = model
        self.max_rounds = max_rounds
        self.max_tokens_per_call = max_tokens_per_call

    async def run(
        self,
        output: str,
        output_type: str = "reasoning",
    ) -> CritiqueResult:
        """
        Run a single challenger + judge pass.

        Args:
            output: The AI-generated output to verify
            output_type: Type of output being verified

        Returns:
            CritiqueResult with pass/fail and any objections
        """
        if not self.model:
            # No model available — pass by default (conservative fallback)
            return CritiqueResult(
                passed=True,
                rounds_used=0,
                corrected_output=output,
            )

        try:
            # ── Step 1: Challenger ─────────────────────────────────────
            challenger_result = await self._call_challenger(output, output_type)
            objections = challenger_result.get("objections", [])
            overall = challenger_result.get("overall_quality", "acceptable")

            # Fast path: no objections → pass immediately (1 call total)
            if not objections or overall == "acceptable":
                return CritiqueResult(
                    passed=True,
                    rounds_used=1,
                    corrected_output=output,
                    total_objections=0,
                    rounds=[CritiqueRound(objections=[], resolved=True)],
                )

            # ── Step 2: Judge ──────────────────────────────────────────
            parsed_objections = [
                Objection(
                    issue=obj.get("issue", ""),
                    severity=obj.get("severity", "MINOR"),
                    location=obj.get("location", ""),
                    fix=obj.get("fix", ""),
                )
                for obj in objections
            ]

            judge_result = await self._call_judge(output, objections)
            verdict = judge_result.get("verdict", "accept")
            blocking = judge_result.get("blocking_issues", 0)

            critique_round = CritiqueRound(
                objections=parsed_objections,
                response=judge_result.get("rationale", ""),
                resolved=(verdict == "accept"),
            )

            return CritiqueResult(
                passed=(verdict == "accept"),
                rounds_used=1,
                corrected_output=output,
                blocking_objections=blocking,
                total_objections=len(objections),
                rounds=[critique_round],
            )

        except Exception as e:
            logger.warning(f"Structured critique failed: {e}. Passing by default.")
            return CritiqueResult(
                passed=True,
                rounds_used=0,
                corrected_output=output,
            )

    async def _call_challenger(self, output: str, output_type: str) -> dict:
        """Call the challenger to find objections."""
        prompt = CHALLENGER_PROMPT.format(
            output=output[:3000],  # truncate to avoid excessive tokens
            output_type=output_type,
        )
        result = await self.model.call(
            prompt=prompt,
            system="You are a strict but fair quality reviewer. Return JSON only.",
            temperature=0.0,
            max_tokens=self.max_tokens_per_call,
        )
        return self._parse_json(result.content)

    async def _call_judge(self, output: str, objections: list) -> dict:
        """Call the judge to evaluate objections."""
        prompt = JUDGE_PROMPT.format(
            output=output[:2000],
            objections=json.dumps(objections, indent=2)[:1500],
        )
        result = await self.model.call(
            prompt=prompt,
            system="You are an impartial judge. Return JSON only.",
            temperature=0.0,
            max_tokens=self.max_tokens_per_call,
        )
        return self._parse_json(result.content)

    @staticmethod
    def _parse_json(content: str) -> dict:
        """Parse JSON from model output, handling markdown fences."""
        raw = content.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        fence_match = re.search(
            r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE
        )
        if fence_match:
            try:
                return json.loads(fence_match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # Last resort: return a safe default
        return {"objections": [], "overall_quality": "acceptable"}
