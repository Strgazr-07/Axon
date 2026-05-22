"""
Sliding Window — Zone B eviction and compression logic.

When Zone B exceeds its fill threshold, lowest-scored chunks are
compressed to episode summaries and evicted. This module handles
the scoring, eviction selection, and compression pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from axon.context.schemas import ContextChunk

logger = logging.getLogger(__name__)


@dataclass
class EvictionResult:
    """Result of a Zone B eviction pass."""
    kept_chunks: list[ContextChunk]
    evicted_chunks: list[ContextChunk]
    tokens_freed: int
    tokens_remaining: int


class SlidingWindow:
    """
    Manages Zone B content as a sliding window.

    When fill reaches the eviction threshold:
    1. Score all chunks by relevance × recency × importance
    2. Sort by score ascending (lowest score = evict first)
    3. Remove lowest-scored chunks until under threshold
    4. Return evicted chunks for compression to Memory Core
    """

    def __init__(
        self,
        budget_tokens: int = 14_000,
        eviction_threshold: float = 0.75,
    ) -> None:
        self.budget_tokens = budget_tokens
        self.eviction_threshold = eviction_threshold

    def should_evict(self, chunks: list[ContextChunk]) -> bool:
        """Check if eviction is needed."""
        total = sum(c.token_count for c in chunks)
        return total > (self.budget_tokens * self.eviction_threshold)

    def evict(
        self,
        chunks: list[ContextChunk],
        target_fill: float = 0.6,
    ) -> EvictionResult:
        """
        Evict lowest-scored chunks to bring Zone B under target fill.

        Args:
            chunks: All current Zone B chunks
            target_fill: Target fill rate after eviction (default 60%)

        Returns:
            EvictionResult with kept and evicted chunk lists
        """
        if not self.should_evict(chunks):
            return EvictionResult(
                kept_chunks=chunks,
                evicted_chunks=[],
                tokens_freed=0,
                tokens_remaining=sum(c.token_count for c in chunks),
            )

        target_tokens = int(self.budget_tokens * target_fill)

        # Sort by composite score (lowest first — evict first)
        scored = sorted(chunks, key=lambda c: c.composite_score)

        evicted: list[ContextChunk] = []
        kept: list[ContextChunk] = []
        kept_tokens = 0

        # Walk from highest scored to lowest, keeping what fits
        for chunk in reversed(scored):
            if kept_tokens + chunk.token_count <= target_tokens:
                kept.append(chunk)
                kept_tokens += chunk.token_count
            else:
                evicted.append(chunk)

        tokens_freed = sum(c.token_count for c in evicted)

        logger.info(
            f"Sliding window eviction: {len(evicted)} chunks evicted "
            f"({tokens_freed} tokens freed), {len(kept)} chunks kept "
            f"({kept_tokens} tokens)"
        )

        return EvictionResult(
            kept_chunks=list(reversed(kept)),  # Preserve order
            evicted_chunks=evicted,
            tokens_freed=tokens_freed,
            tokens_remaining=kept_tokens,
        )

    @staticmethod
    def update_recency_scores(chunks: list[ContextChunk]) -> list[ContextChunk]:
        """Update recency scores based on chunk position (newer = higher)."""
        if not chunks:
            return chunks

        for i, chunk in enumerate(chunks):
            # Linear decay: newest chunk gets 1.0, oldest gets ~0.1
            chunk.recency_score = max(0.1, (i + 1) / len(chunks))

        return chunks
