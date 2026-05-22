"""Runtime helpers for crystal injection and invalidation loops."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import re

from axon.memory.contradiction_detector import ContradictionDetector
from axon.memory.crystal_expiry import CrystalExpiryManager
from axon.memory.crystal_versioner import CrystalVersioner
from axon.memory.models import AgentFailure, ContradictionEvent, Crystal, CrystalScope


@dataclass
class CrystalSelection:
    """Selection result for a task-scoped crystal injection pass."""

    crystals: list[Crystal]
    token_budget: int
    tokens_used: int


class MemoryRuntime:
    """
    Lightweight memory runtime around versioning + expiry + contradiction checks.

    This keeps the architecture's invalidation loop active without requiring an
    external vector store for local development.
    """

    def __init__(
        self,
        *,
        versioner: CrystalVersioner | None = None,
        expiry_manager: CrystalExpiryManager | None = None,
        contradiction_detector: ContradictionDetector | None = None,
        injection_token_budget: int = 600,
    ) -> None:
        self.expiry = expiry_manager or CrystalExpiryManager()
        self.versioner = versioner or CrystalVersioner(expiry_manager=self.expiry)
        self.contradiction_detector = contradiction_detector or ContradictionDetector()
        self.injection_token_budget = injection_token_budget

    def add_crystal(
        self,
        rule: str,
        scope: CrystalScope,
        *,
        confidence: float = 0.6,
        metadata: dict | None = None,
    ) -> Crystal:
        return self.versioner.create(
            rule=rule.strip(),
            scope=scope,
            confidence=confidence,
            metadata=metadata,
        )

    def list_crystals(self) -> list[Crystal]:
        self.versioner.archive_expired()
        return self.versioner.list_all()

    def select_for_task(
        self,
        task_description: str,
        *,
        task_type: str | None = None,
        max_items: int = 12,
    ) -> CrystalSelection:
        self.versioner.archive_expired()
        task = task_description.strip().lower()
        task_tokens = _tokenize(task)

        scored: list[tuple[Crystal, float]] = []
        for crystal in self.versioner.list_active():
            score = self._score_for_task(crystal, task, task_tokens, task_type or "")
            scored.append((crystal, score))

        scored.sort(key=lambda item: item[1], reverse=True)

        selected: list[Crystal] = []
        used = 0
        for crystal, _ in scored:
            if len(selected) >= max_items:
                break
            est_tokens = max(6, math.ceil(len(crystal.rule) / 4))
            if used + est_tokens > self.injection_token_budget:
                continue
            selected.append(crystal)
            used += est_tokens

        return CrystalSelection(
            crystals=selected,
            token_budget=self.injection_token_budget,
            tokens_used=used,
        )

    def confirm_used(self, crystal_ids: list[str]) -> None:
        for crystal_id in crystal_ids:
            try:
                self.versioner.increment_confirmation(crystal_id)
            except KeyError:
                continue

    def process_failure(
        self,
        *,
        task_id: str,
        sub_task_id: str,
        error_message: str,
        last_action: str = "",
    ) -> list[ContradictionEvent]:
        active = self.versioner.list_active()
        if not active:
            return []
        active_by_id = {crystal.id: crystal for crystal in active}
        failure = AgentFailure(
            task_id=task_id,
            sub_task_id=sub_task_id,
            error_message=error_message,
            last_action=last_action,
            timestamp=datetime.utcnow(),
        )
        events = self.contradiction_detector.check_failure_against_crystals(
            failure=failure,
            active_crystals=active,
        )
        for crystal in active_by_id.values():
            try:
                self.versioner.update(crystal)
            except KeyError:
                continue
        return events

    @staticmethod
    def _score_for_task(
        crystal: Crystal,
        task: str,
        task_tokens: set[str],
        task_type: str,
    ) -> float:
        rule_tokens = _tokenize(crystal.rule.lower())
        overlap = len(task_tokens.intersection(rule_tokens))
        relevance = overlap / max(1, len(rule_tokens))

        age_days = max(0, (datetime.utcnow() - crystal.last_confirmed_at).days)
        recency = math.exp(-age_days / 30.0)

        confirms = min(1.0, math.log(crystal.confirmed_count + 1, 8))
        scope_match = 1.0 if task_type and task_type.lower() in crystal.scope.value.lower() else 0.0

        if task and task in crystal.rule.lower():
            relevance = max(relevance, 0.9)

        return 0.45 * relevance + 0.25 * recency + 0.2 * confirms + 0.1 * scope_match


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_./-]+", text.lower())
    return {token for token in tokens if len(token) > 2}

