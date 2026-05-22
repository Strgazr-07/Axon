"""Versioned crystal storage and lifecycle operations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime

from axon.memory.crystal_expiry import CrystalExpiryManager
from axon.memory.models import Crystal, CrystalScope, CrystalStatus, MemoryTier


@dataclass
class VersionUpdateResult:
    """Result of creating a new crystal version."""

    previous_id: str
    new_id: str
    new_version: int


class CrystalVersioner:
    """
    In-memory versioned crystal store.

    Crystals are never deleted; status transitions preserve history.
    """

    def __init__(self, expiry_manager: CrystalExpiryManager | None = None) -> None:
        self.expiry = expiry_manager or CrystalExpiryManager()
        self._store: dict[str, Crystal] = {}

    def create(
        self,
        rule: str,
        scope: CrystalScope,
        *,
        confidence: float = 0.5,
        metadata: dict | None = None,
    ) -> Crystal:
        crystal = Crystal.new(rule=rule, scope=scope, confidence=confidence, metadata=metadata)
        crystal.ttl_days = self.expiry.ttl_for_scope(scope)
        self._store[crystal.id] = crystal
        return deepcopy(crystal)

    def get(self, crystal_id: str) -> Crystal | None:
        crystal = self._store.get(crystal_id)
        return deepcopy(crystal) if crystal else None

    def list_all(self) -> list[Crystal]:
        return [deepcopy(c) for c in self._store.values()]

    def list_active(self) -> list[Crystal]:
        return [
            deepcopy(c)
            for c in self._store.values()
            if c.status == CrystalStatus.ACTIVE and not self.expiry.is_expired(c)
        ]

    def update(self, crystal: Crystal) -> None:
        if crystal.id not in self._store:
            raise KeyError(f"Crystal {crystal.id} not found.")
        self._store[crystal.id] = deepcopy(crystal)

    def supersede(
        self,
        crystal_id: str,
        *,
        new_rule: str,
        confidence: float | None = None,
        metadata: dict | None = None,
    ) -> VersionUpdateResult:
        old = self._require(crystal_id)
        old.status = CrystalStatus.SUPERSEDED
        old.superseded_at = datetime.utcnow()
        self._store[old.id] = old

        new = deepcopy(old)
        new.id = Crystal.new(rule=new_rule, scope=old.scope).id
        new.rule = new_rule
        new.version = old.version + 1
        new.supersedes = old.id
        new.status = CrystalStatus.ACTIVE
        new.contradiction_count = 0
        new.demoted_at = None
        new.superseded_at = None
        new.created_at = datetime.utcnow()
        new.last_confirmed_at = datetime.utcnow()
        if confidence is not None:
            new.confidence = confidence
        if metadata:
            merged = dict(new.metadata)
            merged.update(metadata)
            new.metadata = merged

        self._store[new.id] = new
        return VersionUpdateResult(previous_id=old.id, new_id=new.id, new_version=new.version)

    def demote(self, crystal_id: str, reason: str = "") -> Crystal:
        crystal = self._require(crystal_id)
        crystal.tier = MemoryTier.ABSTRACTION
        crystal.status = CrystalStatus.FLAGGED_FOR_REVIEW
        crystal.demoted_at = datetime.utcnow()
        if reason:
            crystal.metadata["demotion_reason"] = reason
        self._store[crystal.id] = crystal
        return deepcopy(crystal)

    def archive_expired(self) -> list[str]:
        archived: list[str] = []
        for crystal in self._store.values():
            if crystal.status != CrystalStatus.ACTIVE:
                continue
            if self.expiry.is_expired(crystal):
                crystal.status = CrystalStatus.ARCHIVED
                crystal.metadata["archived_reason"] = "ttl_expired"
                archived.append(crystal.id)
        return archived

    def increment_confirmation(self, crystal_id: str, amount: int = 1) -> Crystal:
        crystal = self._require(crystal_id)
        crystal.confirmed_count += max(1, amount)
        crystal.last_confirmed_at = datetime.utcnow()
        crystal.contradiction_count = max(0, crystal.contradiction_count - 1)
        self._store[crystal.id] = crystal
        return deepcopy(crystal)

    def _require(self, crystal_id: str) -> Crystal:
        crystal = self._store.get(crystal_id)
        if not crystal:
            raise KeyError(f"Crystal {crystal_id} not found.")
        return deepcopy(crystal)
