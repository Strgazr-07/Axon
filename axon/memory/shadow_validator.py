"""Shadow validation for candidate crystals before promotion."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from axon.memory.models import (
    Crystal,
    ShadowRunResult,
    ShadowTestTask,
    ShadowValidationResult,
)


RunnerFn = Callable[[ShadowTestTask, Crystal | None], Awaitable[ShadowRunResult]]


class CrystalShadowValidator:
    """
    Compare baseline vs candidate-injected outcomes on held-out tasks.
    """

    def __init__(
        self,
        baseline_runner: RunnerFn | None = None,
        injected_runner: RunnerFn | None = None,
        minimum_improvement: float = 0.02,
    ) -> None:
        self.baseline_runner = baseline_runner
        self.injected_runner = injected_runner
        self.minimum_improvement = minimum_improvement

    async def validate_candidate(
        self,
        candidate: Crystal,
        test_task: ShadowTestTask,
    ) -> ShadowValidationResult:
        if self.baseline_runner is None or self.injected_runner is None:
            raise RuntimeError(
                "CrystalShadowValidator requires baseline_runner and injected_runner "
                "to be configured before validate_candidate() is called."
            )
        baseline = await self.baseline_runner(test_task, None)
        with_candidate = await self.injected_runner(test_task, candidate)
        improvement = self.compare_outcomes(baseline, with_candidate)

        approved = improvement >= self.minimum_improvement
        recommendation = "promote" if approved else "reject"
        return ShadowValidationResult(
            approved=approved,
            improvement_score=improvement,
            recommendation=recommendation,
            baseline=baseline,
            with_candidate=with_candidate,
        )

    @staticmethod
    def compare_outcomes(baseline: ShadowRunResult, with_candidate: ShadowRunResult) -> float:
        pass_delta = (1.0 if with_candidate.passed else 0.0) - (1.0 if baseline.passed else 0.0)
        score_delta = with_candidate.score - baseline.score
        return 0.5 * pass_delta + 0.5 * score_delta
