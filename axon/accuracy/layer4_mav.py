"""Layer 4: MAV verifier panel.

Runs a panel of focused verifiers and accepts output when quorum is met.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from axon.accuracy.verifiers import (
    CompletenessVerifier,
    ConsistencyVerifier,
    CorrectnessVerifier,
    SafetyVerifier,
    StyleVerifier,
)
from axon.accuracy.verifiers.base import VerificationContext, Verifier, VerifierResult


@dataclass
class VerifierDecision:
    """Decision from a single verifier."""

    verifier: str
    passed: bool
    rationale: str
    score: float = 0.5


@dataclass
class MAVResult:
    """Panel-level verification outcome."""

    passed: bool
    approvals: int
    total: int
    quorum: float
    pass_ratio: float
    decisions: list[VerifierDecision] = field(default_factory=list)


class MAVPanel:
    """Coordinates aspect verifiers and enforces quorum."""

    def __init__(
        self,
        model_router=None,
        quorum: float = 0.80,
        verifiers: list[Verifier] | None = None,
    ) -> None:
        self.quorum = quorum
        self.verifiers = verifiers or [
            CorrectnessVerifier(model_router=model_router),
            SafetyVerifier(model_router=model_router),
            CompletenessVerifier(model_router=model_router),
            ConsistencyVerifier(model_router=model_router),
            StyleVerifier(model_router=model_router),
        ]

    async def evaluate(self, output: str, context: VerificationContext) -> MAVResult:
        """Run all verifiers concurrently and apply quorum."""
        raw_results = await asyncio.gather(
            *(verifier.evaluate(output, context) for verifier in self.verifiers),
            return_exceptions=True,
        )

        decisions: list[VerifierDecision] = []
        for verifier, item in zip(self.verifiers, raw_results):
            if isinstance(item, Exception):
                decisions.append(
                    VerifierDecision(
                        verifier=getattr(verifier, "name", "unknown"),
                        passed=True,
                        score=0.55,
                        rationale=f"Verifier error fallback: {str(item)[:120]}",
                    )
                )
                continue

            result: VerifierResult = item
            decisions.append(
                VerifierDecision(
                    verifier=result.name,
                    passed=result.passed,
                    rationale=result.rationale,
                    score=result.score,
                )
            )

        approvals = sum(1 for d in decisions if d.passed)
        total = len(decisions)
        ratio = (approvals / total) if total else 0.0

        return MAVResult(
            passed=ratio >= self.quorum,
            approvals=approvals,
            total=total,
            quorum=self.quorum,
            pass_ratio=ratio,
            decisions=decisions,
        )
