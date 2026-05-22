"""Layer 3: Adaptive CISC voting.

When executable grounding fails or output is not runnable, sample multiple
reasoning paths and choose the weighted-consensus winner.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from axon.protocol.brief import OutputType

if TYPE_CHECKING:
    from axon.llm.client import LLMClient
    from axon.llm.router import ModelRouter

logger = logging.getLogger(__name__)


@dataclass
class CISCPath:
    """Single sampled path and derived reliability signal."""

    answer: str
    step_confidence: float
    step_confidences: list[float] = field(default_factory=list)
    raw_response: str = ""
    sample_ok: bool = True
    error_kind: str = ""


@dataclass
class CISCResult:
    """Outcome of adaptive CISC aggregation."""

    answer: str
    consensus_strength: float
    samples_used: int
    weak_consensus: bool
    passed: bool
    stop_reason: str
    sample_reliability: float
    paths: list[CISCPath] = field(default_factory=list)


class AdaptiveCISCVoter:
    """Adaptive self-consistency voter with early stopping."""

    def __init__(
        self,
        model_router=None,
        min_samples: int = 3,
        max_samples: int = 12,
        early_stop_confidence: float = 0.88,
        weak_consensus_threshold: float = 0.70,
    ) -> None:
        self.model_router = model_router
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.early_stop_confidence = early_stop_confidence
        self.weak_consensus_threshold = weak_consensus_threshold
        self.llm: Any = None
        if model_router is not None:
            # v0.5: ModelClient has a .client attribute
            if hasattr(model_router, 'client'):
                self.llm = model_router.client
            # v0.4 compat: ModelRouter has get_client()
            elif hasattr(model_router, 'get_client'):
                from axon.llm.router import OperationType
                self.llm = model_router.get_client(OperationType.CISC_SAMPLING)

    async def vote(
        self,
        candidate_output: str,
        output_type: OutputType,
        failure_hint: str = "",
    ) -> CISCResult:
        """Sample multiple paths and return weighted-consensus winner."""
        paths: list[CISCPath] = []
        stop_reason = "max_samples_reached"

        for sample_idx in range(self.max_samples):
            path = await self._sample_path(
                candidate_output=candidate_output,
                output_type=output_type,
                failure_hint=failure_hint,
                sample_idx=sample_idx,
            )
            paths.append(path)

            if not path.sample_ok and path.error_kind in {"verifier_unavailable", "rate_limited"}:
                stop_reason = path.error_kind
                break

            if len(paths) >= self.min_samples:
                winner, strength, reliability = self._compute_weighted_consensus(paths, output_type)
                if strength >= self.early_stop_confidence:
                    stop_reason = "early_stop_strong_consensus"
                    weak = strength < self.weak_consensus_threshold
                    return CISCResult(
                        answer=winner,
                        consensus_strength=strength,
                        samples_used=len(paths),
                        weak_consensus=weak,
                        passed=(not weak and reliability >= 0.6),
                        stop_reason=stop_reason,
                        sample_reliability=reliability,
                        paths=paths,
                    )

        winner, strength, reliability = self._compute_weighted_consensus(paths, output_type)
        weak = strength < self.weak_consensus_threshold
        return CISCResult(
            answer=winner,
            consensus_strength=strength,
            samples_used=len(paths),
            weak_consensus=weak,
            passed=(not weak and reliability >= 0.6),
            stop_reason=stop_reason,
            sample_reliability=reliability,
            paths=paths,
        )

    async def _sample_path(
        self,
        candidate_output: str,
        output_type: OutputType,
        failure_hint: str,
        sample_idx: int,
    ) -> CISCPath:
        prompt = self._build_sampling_prompt(
            candidate_output=candidate_output,
            output_type=output_type,
            failure_hint=failure_hint,
        )
        temperature = self._sample_temperature(sample_idx)

        try:
            llm = self._get_llm()
            result = await llm.complete(
                prompt=prompt,
                system_prompt=(
                    "You are a strict verification model. Return JSON only. "
                    "Do not include markdown fences."
                ),
                temperature=temperature,
                max_tokens=1200,
            )
            payload = self._parse_sampling_payload(result.content)
            answer = str(payload.get("answer", "")).strip()
            if not answer:
                answer = candidate_output

            step_confidences = self._coerce_confidence_list(payload.get("step_confidences"))
            score = self._score_step_level_confidence(step_confidences)

            return CISCPath(
                answer=answer,
                step_confidence=score,
                step_confidences=step_confidences,
                raw_response=result.content,
                sample_ok=True,
            )
        except Exception as exc:
            logger.warning(f"CISC sample failed (sample={sample_idx + 1}): {exc}")
            error_kind = self._classify_error(str(exc))
            return CISCPath(
                answer=candidate_output,
                step_confidence=0.0,
                step_confidences=[0.0],
                raw_response=str(exc),
                sample_ok=False,
                error_kind=error_kind,
            )

    def _get_llm(self) -> "LLMClient":
        if self.llm is None:
            from axon.llm.client import LLMClient

            self.llm = LLMClient()
        return self.llm

    def _build_sampling_prompt(
        self,
        candidate_output: str,
        output_type: OutputType,
        failure_hint: str,
    ) -> str:
        output_hint = (
            "Return runnable Python code only in answer." if output_type == OutputType.CODE
            else "Return the best corrected answer text."
        )

        return (
            "We are performing adaptive self-consistency verification.\n"
            "Given a candidate answer that may be wrong, produce your best corrected answer.\n"
            "Estimate confidence per reasoning step and return strict JSON with keys:"
            " answer (string), step_confidences (list of 0..1 floats), brief_steps (list of short strings).\n"
            f"Output type: {output_type.value}\n"
            f"Verifier guidance: {output_hint}\n"
            f"Failure hint: {failure_hint or 'none'}\n"
            "Candidate output:\n"
            f"{candidate_output}\n"
        )

    @staticmethod
    def _sample_temperature(sample_idx: int) -> float:
        # Gradually increase diversity while keeping samples bounded.
        return min(0.90, 0.35 + 0.05 * sample_idx)

    @staticmethod
    def _parse_sampling_payload(content: str) -> dict[str, object]:
        raw = content.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        fence_match = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            try:
                return json.loads(fence_match.group(1).strip())
            except json.JSONDecodeError:
                pass

        return {"answer": raw, "step_confidences": [0.45]}

    @staticmethod
    def _coerce_confidence_list(value: object) -> list[float]:
        if not isinstance(value, list):
            return [0.5]

        confidences: list[float] = []
        for item in value:
            try:
                num = float(item)
            except (TypeError, ValueError):
                continue
            confidences.append(max(0.0, min(1.0, num)))

        return confidences or [0.5]

    @staticmethod
    def _score_step_level_confidence(step_confidences: list[float]) -> float:
        mean_confidence = statistics.mean(step_confidences)
        variance = statistics.pvariance(step_confidences) if len(step_confidences) > 1 else 0.0
        score = mean_confidence * (1.0 - min(variance, 1.0))
        return max(0.05, min(1.0, score))

    def _compute_weighted_consensus(
        self,
        paths: list[CISCPath],
        output_type: OutputType,
    ) -> tuple[str, float, float]:
        grouped: dict[str, dict[str, float | str]] = {}

        for path in paths:
            signature = self._signature(path.answer, output_type)
            if signature not in grouped:
                grouped[signature] = {"answer": path.answer, "weight": 0.0}
            grouped[signature]["weight"] = float(grouped[signature]["weight"]) + path.step_confidence

        total_weight = sum(float(item["weight"]) for item in grouped.values())
        valid_samples = sum(1 for p in paths if p.sample_ok)
        sample_reliability = (valid_samples / len(paths)) if paths else 0.0
        if total_weight <= 0:
            return paths[0].answer if paths else "", 0.0, sample_reliability

        winner = max(grouped.values(), key=lambda x: float(x["weight"]))
        raw_strength = float(winner["weight"]) / total_weight
        strength = raw_strength * sample_reliability
        return str(winner["answer"]), strength, sample_reliability

    @staticmethod
    def _signature(answer: str, output_type: OutputType) -> str:
        text = answer.strip()
        if output_type == OutputType.CODE:
            text = re.sub(r"```(?:python)?", "", text, flags=re.IGNORECASE)
            text = text.replace("```", "")
            lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
            return "\n".join(lines)

        normalized = re.sub(r"\s+", " ", text).strip().lower()
        return normalized

    @staticmethod
    def _classify_error(error_text: str) -> str:
        text = (error_text or "").lower()
        if "rate limit" in text or "rate_limit_exceeded" in text:
            return "rate_limited"
        if "not found" in text or "not supported" in text:
            return "verifier_unavailable"
        return "unknown"
