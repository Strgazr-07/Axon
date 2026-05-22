"""Automatic contradiction detection between failures and active crystals."""

from __future__ import annotations

import re

from axon.memory.models import (
    AgentFailure,
    ContradictionEvent,
    Crystal,
    CrystalStatus,
    MemoryTier,
)


class ContradictionDetector:
    """
    Scores failure/crystal contradictions and demotes noisy crystals.
    """

    def __init__(
        self,
        contradiction_threshold: float = 0.45,
        demotion_threshold: int = 3,
    ) -> None:
        self.contradiction_threshold = contradiction_threshold
        self.demotion_threshold = demotion_threshold

    def check_failure_against_crystals(
        self,
        failure: AgentFailure,
        active_crystals: list[Crystal],
    ) -> list[ContradictionEvent]:
        events: list[ContradictionEvent] = []
        for crystal in active_crystals:
            if crystal.status != CrystalStatus.ACTIVE:
                continue
            score = self._score_contradiction(failure, crystal)
            if score < self.contradiction_threshold:
                continue
            crystal.contradiction_count += 1
            demoted = False
            if crystal.contradiction_count >= self.demotion_threshold:
                crystal.tier = MemoryTier.ABSTRACTION
                crystal.status = CrystalStatus.FLAGGED_FOR_REVIEW
                demoted = True
            events.append(
                ContradictionEvent(
                    crystal_id=crystal.id,
                    task_id=failure.task_id,
                    sub_task_id=failure.sub_task_id,
                    score=score,
                    reason=self._reason(failure, crystal, score),
                    demoted=demoted,
                )
            )
        return events

    @staticmethod
    def _score_contradiction(failure: AgentFailure, crystal: Crystal) -> float:
        fail_text = f"{failure.error_message} {failure.last_action}".lower()
        rule_text = crystal.rule.lower()

        fail_tokens = _tokenize(fail_text)
        rule_tokens = _tokenize(rule_text)
        if not fail_tokens or not rule_tokens:
            return 0.0

        overlap = len(fail_tokens.intersection(rule_tokens))
        overlap_ratio = overlap / max(1, len(rule_tokens))

        neg_markers = ["not", "invalid", "fail", "missing", "denied", "error", "cannot"]
        neg_hits = sum(1 for marker in neg_markers if marker in fail_text)
        neg_signal = min(1.0, neg_hits / 3.0)

        return 0.65 * overlap_ratio + 0.35 * neg_signal

    @staticmethod
    def _reason(failure: AgentFailure, crystal: Crystal, score: float) -> str:
        preview = failure.error_message.strip().replace("\n", " ")[:120]
        return (
            f"Failure appears to contradict crystal guidance "
            f"(score={score:.2f}): '{preview}' vs rule '{crystal.rule[:90]}'"
        )


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_./-]+", text.lower())
    return {token for token in tokens if len(token) > 2}
