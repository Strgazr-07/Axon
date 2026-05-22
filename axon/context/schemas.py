"""
Zone-Aware Context schema types.

Defines the data structures for the three-zone context layout:
  Zone A (frozen) — system prompt + crystals + task description
  Zone B (sliding) — task-specific content with eviction
  Zone C (current) — active step + output buffer
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ZoneType(str, Enum):
    FROZEN = "frozen"       # Zone A — never changes during a task
    SLIDING = "sliding"     # Zone B — managed with eviction
    CURRENT = "current"     # Zone C — always the most recent content


class ContextChunk(BaseModel):
    """A single chunk of content that can be placed in any zone."""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    content: str
    token_count: int = 0
    relevance_score: float = 0.5
    recency_score: float = 0.5
    importance_score: float = 0.5
    source: str = ""
    zone: ZoneType = ZoneType.SLIDING
    created_at: datetime = Field(default_factory=datetime.now)

    @property
    def composite_score(self) -> float:
        """Score = 0.5 * relevance + 0.3 * recency + 0.2 * importance."""
        return (0.5 * self.relevance_score +
                0.3 * self.recency_score +
                0.2 * self.importance_score)


class Zone(BaseModel):
    """A single zone within the context window."""
    zone_type: ZoneType
    chunks: list[ContextChunk] = Field(default_factory=list)
    budget_tokens: int = 0
    used_tokens: int = 0

    @property
    def fill_rate(self) -> float:
        """What fraction of the budget is used."""
        if self.budget_tokens == 0:
            return 0.0
        return self.used_tokens / self.budget_tokens

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.budget_tokens - self.used_tokens)

    def add_chunk(self, chunk: ContextChunk) -> bool:
        """Add a chunk if there's room. Returns True if added."""
        if self.used_tokens + chunk.token_count > self.budget_tokens:
            return False
        self.chunks.append(chunk)
        self.used_tokens += chunk.token_count
        return True

    def render(self) -> str:
        """Combine all chunks into a single string."""
        return "\n\n".join(c.content for c in self.chunks)


class ContextPacket(BaseModel):
    """Complete context for a single LLM call, respecting the 20K ceiling."""
    zone_a: Zone = Field(default_factory=lambda: Zone(zone_type=ZoneType.FROZEN))
    zone_b: Zone = Field(default_factory=lambda: Zone(zone_type=ZoneType.SLIDING))
    zone_c: Zone = Field(default_factory=lambda: Zone(zone_type=ZoneType.CURRENT))
    total_ceiling: int = 20_000

    @property
    def total_tokens(self) -> int:
        return self.zone_a.used_tokens + self.zone_b.used_tokens + self.zone_c.used_tokens

    @property
    def within_ceiling(self) -> bool:
        return self.total_tokens <= self.total_ceiling

    def render_full_prompt(self) -> str:
        """Assemble the complete prompt from all zones."""
        parts = []
        if self.zone_a.chunks:
            parts.append(self.zone_a.render())
        if self.zone_b.chunks:
            parts.append(self.zone_b.render())
        if self.zone_c.chunks:
            parts.append(self.zone_c.render())
        return "\n\n".join(parts)


class ContextHealthReport(BaseModel):
    """Track context health metrics across agent calls."""
    zone_b_avg_fill_rate: float = 0.0
    evictions_this_task: int = 0
    tokens_saved_by_eviction: int = 0
    estimated_attention_quality: float = 1.0
    total_calls: int = 0
