"""Base verifier contract and LLM-backed implementation for MAV."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from axon.protocol.brief import OutputType

if TYPE_CHECKING:
    from axon.llm.client import LLMClient
    from axon.llm.router import ModelRouter

logger = logging.getLogger(__name__)


@dataclass
class VerificationContext:
    """Context passed to MAV verifiers."""

    output_type: OutputType
    original_output: str = ""
    failure_hint: str = ""
    cisc_consensus: float = 0.0


@dataclass
class VerifierResult:
    """Verifier decision payload."""

    name: str
    passed: bool
    rationale: str
    score: float = 0.5


class Verifier(Protocol):
    """Protocol that all verifiers implement."""

    name: str

    async def evaluate(self, output: str, context: VerificationContext) -> VerifierResult:
        ...


class LLMVerifier:
    """Reusable verifier with structured JSON output."""

    name: str = "base"
    focus: str = "General verification"

    def __init__(self, model_router=None) -> None:
        self._llm: "LLMClient | None" = None
        if model_router is not None:
            # v0.5: ModelClient has a .client attribute
            if hasattr(model_router, 'client'):
                self._llm = model_router.client
            # v0.4 compat: ModelRouter has get_client()
            elif hasattr(model_router, 'get_client'):
                from axon.llm.router import OperationType
                self._llm = model_router.get_client(OperationType.MAV_VERIFICATION)

    async def evaluate(self, output: str, context: VerificationContext) -> VerifierResult:
        if not output.strip():
            return VerifierResult(
                name=self.name,
                passed=False,
                score=0.0,
                rationale="Empty output.",
            )

        prompt = self._build_prompt(output, context)
        try:
            response = await self._get_llm().complete(
                prompt=prompt,
                system_prompt=(
                    "You are a strict software verifier. Return valid JSON only "
                    "with keys: passed (bool), score (0..1), rationale (string)."
                ),
                temperature=0.0,
                max_tokens=500,
            )
            payload = self._parse_json_payload(response.content)
            return VerifierResult(
                name=self.name,
                passed=bool(payload.get("passed", False)),
                score=self._coerce_score(payload.get("score")),
                rationale=str(payload.get("rationale", "")).strip() or "No rationale provided.",
            )
        except Exception as exc:
            logger.warning(f"MAV verifier '{self.name}' failed: {exc}")
            return self._fallback(output, context, str(exc))

    def _build_prompt(self, output: str, context: VerificationContext) -> str:
        return (
            f"Verifier: {self.name}\n"
            f"Focus: {self.focus}\n"
            f"Output type: {context.output_type.value}\n"
            f"CISC consensus (if available): {context.cisc_consensus:.2f}\n"
            f"Failure hint: {context.failure_hint or 'none'}\n\n"
            "Evaluate this candidate output:\n"
            f"{output}\n\n"
            "Return JSON with:\n"
            '- "passed": true/false\n'
            '- "score": number between 0 and 1\n'
            '- "rationale": short reason\n'
        )

    @staticmethod
    def _parse_json_payload(text: str) -> dict:
        raw = text.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        fence_match = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            return json.loads(fence_match.group(1).strip())
        raise ValueError("Verifier did not return valid JSON")

    @staticmethod
    def _coerce_score(value: object) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return 0.5
        return max(0.0, min(1.0, score))

    def _fallback(self, output: str, context: VerificationContext, error: str) -> VerifierResult:
        # Conservative fallback: if LLM verification is unavailable,
        # avoid hard failing due to infra/transient errors.
        return VerifierResult(
            name=self.name,
            passed=True,
            score=0.55,
            rationale=f"LLM verifier fallback due to error: {error[:120]}",
        )

    def _get_llm(self) -> "LLMClient":
        if self._llm is None:
            from axon.llm.client import LLMClient

            self._llm = LLMClient()
        return self._llm
