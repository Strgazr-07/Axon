"""
Best-of-N Selector — generate N code candidates, pick the first that passes L2.

More efficient than CISC voting because:
1. Uses temperature sampling (0.3) for output diversity
2. Stops at first passing candidate (early exit)
3. Falls back to best partial score if none pass
4. Each candidate is independently verified by L2 (deterministic)

Typical cost: 2-3 LLM calls (with early exit), vs 3-12 for CISC.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class CandidateResult:
    """Result for one candidate."""

    code: str
    passed_syntax: bool = False
    passed_execution: bool = False
    error: str = ""
    score: float = 0.0


@dataclass
class BestOfNResult:
    """Result of best-of-N selection."""

    selected_code: str
    passed: bool
    candidates_tried: int
    candidates_passed: int
    all_candidates: list[CandidateResult] = field(default_factory=list)


class BestOfNSelector:
    """Generate N code candidates and pick the best one.

    Strategy:
    1. Generate N candidates using temperature sampling
    2. Run L2 (ExecutableGrounder) on each
    3. Return the first that passes L2
    4. If none pass, return the one with the best partial score
    """

    def __init__(
        self,
        model=None,
        n_candidates: int = 3,
        temperature: float = 0.3,
    ) -> None:
        self._model = model
        self.n_candidates = n_candidates
        self.temperature = temperature

    async def select(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        max_tokens: int = 4096,
    ) -> BestOfNResult:
        """Generate N candidates and select the best one.

        Args:
            prompt: The coding task prompt
            system_prompt: System prompt for the model
            max_tokens: Max tokens per candidate

        Returns:
            BestOfNResult with the selected code
        """
        if self._model is None:
            return BestOfNResult(
                selected_code="",
                passed=False,
                candidates_tried=0,
                candidates_passed=0,
            )

        from axon.accuracy.layer2_executable import ExecutableGrounder
        from axon.protocol.brief import OutputType

        grounder = ExecutableGrounder()
        candidates: list[CandidateResult] = []

        for i in range(self.n_candidates):
            try:
                result = await self._model.call(
                    prompt=prompt,
                    system=system_prompt,
                    temperature=self.temperature if i > 0 else 0.0,  # First is greedy
                    max_tokens=max_tokens,
                )
                code = self._extract_code(result.content)
            except Exception as exc:
                logger.warning("Best-of-N candidate %d generation failed: %s", i + 1, exc)
                candidates.append(CandidateResult(code="", error=str(exc)))
                continue

            # Verify with L2
            grounding = await grounder.ground(code, OutputType.CODE)
            candidate = CandidateResult(
                code=code,
                passed_syntax=grounding.method != "syntax",
                passed_execution=grounding.passed,
                error=grounding.error or "",
                score=self._score_candidate(grounding),
            )
            candidates.append(candidate)

            # Early exit on first pass
            if grounding.passed:
                logger.info("Best-of-N: candidate %d passed L2, early exit", i + 1)
                return BestOfNResult(
                    selected_code=code,
                    passed=True,
                    candidates_tried=i + 1,
                    candidates_passed=1,
                    all_candidates=candidates,
                )

        # None passed — pick the best partial score
        passed_count = sum(1 for c in candidates if c.passed_execution)
        if candidates:
            best = max(candidates, key=lambda c: c.score)
            return BestOfNResult(
                selected_code=best.code,
                passed=best.passed_execution,
                candidates_tried=len(candidates),
                candidates_passed=passed_count,
                all_candidates=candidates,
            )

        return BestOfNResult(
            selected_code="",
            passed=False,
            candidates_tried=0,
            candidates_passed=0,
        )

    @staticmethod
    def _score_candidate(grounding) -> float:
        """Score a candidate based on grounding result."""
        score = 0.0
        if grounding.passed:
            score += 100.0
        if grounding.method == "injection":
            score += 50.0  # Definition validated
        if grounding.method != "syntax":
            score += 25.0  # At least syntax passed
        if grounding.exit_code == 0:
            score += 25.0
        return score

    @staticmethod
    def _extract_code(raw: str) -> str:
        """Extract Python code from model output."""
        text = raw.strip()
        # Try extracting from <execute> tags first
        execute_match = re.search(r"<execute>(.*?)</execute>", text, re.DOTALL)
        if execute_match:
            text = execute_match.group(1).strip()
        # Remove markdown fences if present
        fence = re.search(
            r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE
        )
        if fence:
            return fence.group(1).strip()
        return text
