"""
Zone-Aware Context Manager — enforces the 20K ceiling.

Main orchestrator for the zone system. Manages zone building,
sliding window eviction, and context health monitoring.
"""

from __future__ import annotations

import logging

from axon.context.schemas import ContextChunk, ContextHealthReport, ContextPacket
from axon.context.zone_builder import ZoneBuilder

logger = logging.getLogger(__name__)


class ZoneAwareContext:
    """
    Manages zone-aware context for all agent calls.
    Hard ceiling: 20K tokens total per call. No exceptions.
    """

    ZONE_A_BUDGET = 4_000
    ZONE_B_BUDGET = 14_000
    ZONE_C_BUDGET = 2_000
    TOTAL_CEILING = 20_000
    ZONE_B_EVICTION_THRESHOLD = 0.75

    def __init__(
        self,
        zone_a_budget: int | None = None,
        zone_b_budget: int | None = None,
        zone_c_budget: int | None = None,
        total_ceiling: int | None = None,
    ) -> None:
        self.zone_a_budget = zone_a_budget or self.ZONE_A_BUDGET
        self.zone_b_budget = zone_b_budget or self.ZONE_B_BUDGET
        self.zone_c_budget = zone_c_budget or self.ZONE_C_BUDGET
        self.total_ceiling = total_ceiling or self.TOTAL_CEILING

        self._builder = ZoneBuilder(
            zone_a_budget=self.zone_a_budget,
            zone_b_budget=self.zone_b_budget,
            zone_c_budget=self.zone_c_budget,
            total_ceiling=self.total_ceiling,
        )

        # Health tracking
        self._total_calls = 0
        self._total_evictions = 0
        self._total_tokens_evicted = 0
        self._zone_b_fill_rates: list[float] = []

    def build_context(
        self,
        system_prompt: str = "",
        crystals: list[str] | None = None,
        task_description: str = "",
        zone_b_chunks: list[ContextChunk] | None = None,
        current_moment: str = "",
    ) -> ContextPacket:
        """Build a zone-aware context packet for an LLM call."""
        zone_b_chunks = zone_b_chunks or []

        # Evict if Zone B is too full
        zone_b_chunks = self._evict_if_needed(zone_b_chunks)

        # Build the packet
        packet = self._builder.build(
            system_prompt=system_prompt,
            crystals=crystals,
            task_description=task_description,
            zone_b_chunks=zone_b_chunks,
            current_moment=current_moment,
        )

        # Track health
        self._total_calls += 1
        self._zone_b_fill_rates.append(packet.zone_b.fill_rate)

        if not packet.within_ceiling:
            logger.error(
                f"CONTEXT CEILING VIOLATED: {packet.total_tokens} > {self.total_ceiling}"
            )

        return packet

    def _evict_if_needed(self, chunks: list[ContextChunk]) -> list[ContextChunk]:
        """Evict lowest-scored chunks when Zone B exceeds threshold."""
        total_tokens = sum(
            c.token_count or self._builder.count_tokens(c.content)
            for c in chunks
        )
        fill_rate = total_tokens / self.zone_b_budget if self.zone_b_budget > 0 else 0

        if fill_rate <= self.ZONE_B_EVICTION_THRESHOLD:
            return chunks

        # Sort by composite score ascending (lowest score = evict first)
        sorted_chunks = sorted(chunks, key=lambda c: c.composite_score)

        kept: list[ContextChunk] = []
        kept_tokens = 0
        target = int(self.zone_b_budget * self.ZONE_B_EVICTION_THRESHOLD * 0.9)

        # Keep from highest score down
        for chunk in reversed(sorted_chunks):
            token_count = chunk.token_count or self._builder.count_tokens(chunk.content)
            if kept_tokens + token_count <= target:
                kept.append(chunk)
                kept_tokens += token_count
            else:
                self._total_evictions += 1
                self._total_tokens_evicted += token_count

        logger.info(
            f"Zone B eviction: kept {len(kept)}/{len(chunks)} chunks, "
            f"evicted {self._total_tokens_evicted} tokens total"
        )

        return list(reversed(kept))  # Restore original order for kept chunks

    def get_health_report(self) -> ContextHealthReport:
        """Get context health metrics."""
        avg_fill = (
            sum(self._zone_b_fill_rates) / len(self._zone_b_fill_rates)
            if self._zone_b_fill_rates
            else 0.0
        )

        # Estimate attention quality based on fill rate
        # Higher fill = more content in middle = worse attention
        attention_quality = max(0.5, 1.0 - (avg_fill * 0.3))

        return ContextHealthReport(
            zone_b_avg_fill_rate=avg_fill,
            evictions_this_task=self._total_evictions,
            tokens_saved_by_eviction=self._total_tokens_evicted,
            estimated_attention_quality=attention_quality,
            total_calls=self._total_calls,
        )
