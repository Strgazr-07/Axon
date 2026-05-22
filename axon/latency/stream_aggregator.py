"""
Streaming Aggregator — processes agent outputs as they arrive.

Master processes agent output tokens as they arrive instead of
waiting for the agent to finish before beginning analysis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import AsyncIterator

logger = logging.getLogger(__name__)


@dataclass
class PartialResult:
    """A partially parsed result from streaming output."""
    content: str = ""
    is_complete: bool = False
    progress_pct: float = 0.0


class StreamingAggregator:
    """
    Processes agent output as tokens arrive.

    Doesn't wait for agent to finish before beginning analysis.
    Detects completion markers and parses incrementally.
    """

    def __init__(self, completion_markers: list[str] | None = None) -> None:
        self.completion_markers = completion_markers or [
            "</execute>",
            "```\n\n",
            "## END",
        ]

    async def aggregate(
        self,
        token_stream: AsyncIterator[str],
    ) -> str:
        """
        Aggregate streaming tokens into a complete output.

        Args:
            token_stream: Async iterator of output tokens

        Returns:
            Complete aggregated output string
        """
        buffer = ""

        async for token in token_stream:
            buffer += token

            # Check for completion markers
            if self._is_complete(buffer):
                break

        return buffer

    async def aggregate_with_progress(
        self,
        token_stream: AsyncIterator[str],
        on_partial: callable | None = None,
    ) -> str:
        """
        Aggregate with progress callbacks for partial results.

        Args:
            token_stream: Async iterator of output tokens
            on_partial: Callback for partial results

        Returns:
            Complete aggregated output
        """
        buffer = ""
        chunk_count = 0

        async for token in token_stream:
            buffer += token
            chunk_count += 1

            # Periodic progress callback
            if on_partial and chunk_count % 10 == 0:
                partial = PartialResult(
                    content=buffer,
                    is_complete=self._is_complete(buffer),
                    progress_pct=min(1.0, len(buffer) / 4000),  # rough estimate
                )
                await on_partial(partial)

            if self._is_complete(buffer):
                break

        return buffer

    def _is_complete(self, buffer: str) -> bool:
        """Check if the buffer contains a completion marker."""
        return any(marker in buffer for marker in self.completion_markers)
