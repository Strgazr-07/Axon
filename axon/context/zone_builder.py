"""
Zone Builder — assembles zone packets for each LLM call.

Builds the three-zone context layout:
  Zone A (4K, frozen): System prompt + crystals + task description
  Zone B (8K-14K, sliding): Task-specific content with managed eviction
  Zone C (2K, current): Current active step + output buffer
"""

from __future__ import annotations

import logging

import tiktoken

from axon.context.schemas import (
    ContextChunk,
    ContextHealthReport,
    ContextPacket,
    Zone,
    ZoneType,
)

logger = logging.getLogger(__name__)


class ZoneBuilder:
    """Assembles zone packets from task components."""

    def __init__(
        self,
        zone_a_budget: int = 4_000,
        zone_b_budget: int = 14_000,
        zone_c_budget: int = 2_000,
        total_ceiling: int = 20_000,
    ) -> None:
        self.zone_a_budget = zone_a_budget
        self.zone_b_budget = zone_b_budget
        self.zone_c_budget = zone_c_budget
        self.total_ceiling = total_ceiling
        try:
            self._encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._encoder = None

    def count_tokens(self, text: str) -> int:
        """Count tokens in a string."""
        if self._encoder:
            return len(self._encoder.encode(text))
        # Fallback approximation: ~4 chars per token
        return len(text) // 4

    def build(
        self,
        system_prompt: str = "",
        crystals: list[str] | None = None,
        task_description: str = "",
        zone_b_chunks: list[ContextChunk] | None = None,
        current_moment: str = "",
    ) -> ContextPacket:
        """
        Build a complete context packet for an LLM call.

        Zone A is frozen — computed once and reused.
        Zone B slides — managed with eviction when full.
        Zone C is always fresh — current step only.
        """
        crystals = crystals or []
        zone_b_chunks = zone_b_chunks or []

        # ── Build Zone A (frozen) ─────────────────────────────────────
        zone_a = Zone(zone_type=ZoneType.FROZEN, budget_tokens=self.zone_a_budget)

        # System prompt
        if system_prompt:
            chunk = ContextChunk(
                content=system_prompt,
                token_count=self.count_tokens(system_prompt),
                zone=ZoneType.FROZEN,
                source="system_prompt",
                importance_score=1.0,
            )
            zone_a.add_chunk(chunk)

        # Crystals (highest priority knowledge)
        for crystal_text in crystals:
            chunk = ContextChunk(
                content=crystal_text,
                token_count=self.count_tokens(crystal_text),
                zone=ZoneType.FROZEN,
                source="crystal_store",
                importance_score=0.95,
            )
            if not zone_a.add_chunk(chunk):
                logger.warning("Zone A full — crystal dropped from context")
                break

        # Task description
        if task_description:
            chunk = ContextChunk(
                content=task_description,
                token_count=self.count_tokens(task_description),
                zone=ZoneType.FROZEN,
                source="task_description",
                importance_score=0.9,
            )
            zone_a.add_chunk(chunk)

        # ── Build Zone B (sliding window) ─────────────────────────────
        zone_b = Zone(zone_type=ZoneType.SLIDING, budget_tokens=self.zone_b_budget)

        # Sort chunks by composite score (highest first)
        sorted_chunks = sorted(zone_b_chunks, key=lambda c: c.composite_score, reverse=True)
        for chunk in sorted_chunks:
            if chunk.token_count == 0:
                chunk.token_count = self.count_tokens(chunk.content)
            if not zone_b.add_chunk(chunk):
                break  # Zone B full

        # ── Build Zone C (current moment) ─────────────────────────────
        zone_c = Zone(zone_type=ZoneType.CURRENT, budget_tokens=self.zone_c_budget)
        if current_moment:
            chunk = ContextChunk(
                content=current_moment,
                token_count=self.count_tokens(current_moment),
                zone=ZoneType.CURRENT,
                source="current_moment",
                importance_score=1.0,
            )
            zone_c.add_chunk(chunk)

        # ── Assemble and validate ─────────────────────────────────────
        packet = ContextPacket(
            zone_a=zone_a,
            zone_b=zone_b,
            zone_c=zone_c,
            total_ceiling=self.total_ceiling,
        )

        if not packet.within_ceiling:
            logger.error(
                f"Context ceiling violated: {packet.total_tokens} > {self.total_ceiling}. "
                f"Zone A: {zone_a.used_tokens}, Zone B: {zone_b.used_tokens}, "
                f"Zone C: {zone_c.used_tokens}"
            )

        return packet
