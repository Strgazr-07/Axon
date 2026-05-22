"""Distributed-friendly lock manager for non-git resources."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class ResourceLock:
    """Represents an acquired lock."""

    resource_id: str
    owner_id: str
    acquired_at: float
    expires_at: float

    @property
    def is_expired(self) -> bool:
        return time.time() >= self.expires_at


class _InMemoryBackend:
    def __init__(self) -> None:
        self._locks: dict[str, ResourceLock] = {}
        self._mutex = asyncio.Lock()

    async def acquire(self, resource_id: str, owner_id: str, ttl_seconds: int) -> bool:
        async with self._mutex:
            current = self._locks.get(resource_id)
            if current and not current.is_expired and current.owner_id != owner_id:
                return False
            now = time.time()
            self._locks[resource_id] = ResourceLock(
                resource_id=resource_id,
                owner_id=owner_id,
                acquired_at=now,
                expires_at=now + ttl_seconds,
            )
            return True

    async def release(self, resource_id: str, owner_id: str) -> bool:
        async with self._mutex:
            current = self._locks.get(resource_id)
            if not current:
                return False
            if current.owner_id != owner_id and not current.is_expired:
                return False
            self._locks.pop(resource_id, None)
            return True

    async def refresh(self, resource_id: str, owner_id: str, ttl_seconds: int) -> bool:
        async with self._mutex:
            current = self._locks.get(resource_id)
            if not current or current.owner_id != owner_id or current.is_expired:
                return False
            current.expires_at = time.time() + ttl_seconds
            return True

    async def owner(self, resource_id: str) -> str | None:
        async with self._mutex:
            current = self._locks.get(resource_id)
            if current and not current.is_expired:
                return current.owner_id
            return None


class _RedisBackend:
    def __init__(self, redis_client: Any) -> None:
        self.redis = redis_client

    async def acquire(self, resource_id: str, owner_id: str, ttl_seconds: int) -> bool:
        key = f"lock:{resource_id}"
        acquired = await self.redis.set(key, owner_id, nx=True, ex=ttl_seconds)
        return acquired is not None

    async def release(self, resource_id: str, owner_id: str) -> bool:
        key = f"lock:{resource_id}"
        current = await self.redis.get(key)
        if current is None:
            return False
        if isinstance(current, bytes):
            current = current.decode("utf-8", errors="ignore")
        if current != owner_id:
            return False
        await self.redis.delete(key)
        return True

    async def refresh(self, resource_id: str, owner_id: str, ttl_seconds: int) -> bool:
        key = f"lock:{resource_id}"
        current = await self.redis.get(key)
        if isinstance(current, bytes):
            current = current.decode("utf-8", errors="ignore")
        if current != owner_id:
            return False
        await self.redis.expire(key, ttl_seconds)
        return True

    async def owner(self, resource_id: str) -> str | None:
        current = await self.redis.get(f"lock:{resource_id}")
        if current is None:
            return None
        if isinstance(current, bytes):
            return current.decode("utf-8", errors="ignore")
        return str(current)


class ResourceLockManager:
    """Acquire/release TTL locks for shared non-git resources."""

    def __init__(self, redis_client: Any | None = None) -> None:
        self._backend = _RedisBackend(redis_client) if redis_client is not None else _InMemoryBackend()

    async def acquire(self, resource_id: str, owner_id: str, ttl_seconds: int = 30) -> bool:
        return await self._backend.acquire(resource_id, owner_id, ttl_seconds)

    async def release(self, resource_id: str, owner_id: str) -> bool:
        return await self._backend.release(resource_id, owner_id)

    async def refresh(self, resource_id: str, owner_id: str, ttl_seconds: int = 30) -> bool:
        return await self._backend.refresh(resource_id, owner_id, ttl_seconds)

    async def owner(self, resource_id: str) -> str | None:
        return await self._backend.owner(resource_id)
