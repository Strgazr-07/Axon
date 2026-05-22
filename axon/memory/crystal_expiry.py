"""TTL management for crystals by scope."""

from __future__ import annotations

from datetime import datetime

from axon.memory.models import Crystal, CrystalScope


CRYSTAL_TTL_BY_SCOPE: dict[CrystalScope, int | None] = {
    CrystalScope.GLOBAL: None,
    CrystalScope.LANGUAGE: 365,
    CrystalScope.TEAM: 90,
    CrystalScope.PROJECT: 60,
    CrystalScope.API: 30,
    CrystalScope.ENVIRONMENT: 30,
    CrystalScope.TASK_TYPE: 180,
}


class CrystalExpiryManager:
    """Computes expiry state and urgency for crystals."""

    def ttl_for_scope(self, scope: CrystalScope) -> int | None:
        return CRYSTAL_TTL_BY_SCOPE.get(scope)

    def is_expired(self, crystal: Crystal, now: datetime | None = None) -> bool:
        ttl_days = crystal.ttl_days if crystal.ttl_days is not None else self.ttl_for_scope(crystal.scope)
        if ttl_days is None:
            return False
        now = now or datetime.utcnow()
        age_days = (now - crystal.last_confirmed_at).days
        return age_days > ttl_days

    def get_expiry_urgency(self, crystal: Crystal, now: datetime | None = None) -> float:
        ttl_days = crystal.ttl_days if crystal.ttl_days is not None else self.ttl_for_scope(crystal.scope)
        if ttl_days is None:
            return 0.0
        now = now or datetime.utcnow()
        age_days = (now - crystal.last_confirmed_at).days
        return max(0.0, age_days / ttl_days)

    def split_active_and_expired(self, crystals: list[Crystal]) -> tuple[list[Crystal], list[Crystal]]:
        active: list[Crystal] = []
        expired: list[Crystal] = []
        for crystal in crystals:
            if self.is_expired(crystal):
                expired.append(crystal)
            else:
                active.append(crystal)
        return active, expired
