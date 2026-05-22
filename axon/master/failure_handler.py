"""
Failure Handler — retry, re-decompose, escalation logic.

Handles agent failures with a multi-strategy approach:
1. Retry with enriched brief (max 2 retries)
2. Re-decompose into smaller sub-tasks
3. Escalate to human with full context
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from enum import Enum

from axon.protocol.brief import AgentResult, SubTask

logger = logging.getLogger(__name__)


class FailureStrategy(str, Enum):
    RETRY = "retry"
    REDECOMPOSE = "redecompose"
    SKIP = "skip"
    ESCALATE = "escalate"


@dataclass
class FailureDecision:
    """Decision on how to handle a failure."""
    strategy: FailureStrategy
    reason: str
    retry_count: int = 0
    max_retries: int = 2
    enrichment: str = ""  # Additional context for retry


class FailureHandler:
    """
    Handles agent failures with graduated escalation.

    Flow:
    1. First failure → retry with enriched brief
    2. Second failure → retry with more context
    3. Third failure → is sub-task decomposable?
       → Yes → re-decompose
       → No → is sub-task blocking?
          → Yes → escalate to human
          → No → skip and continue
    """

    def __init__(self, max_retries: int = 2) -> None:
        self.max_retries = max_retries
        self._retry_counts: dict[str, int] = {}
        self._failure_log: list[dict] = []

    def handle_failure(
        self,
        result: AgentResult,
        sub_task: SubTask,
        is_blocking: bool = True,
    ) -> FailureDecision:
        """
        Decide how to handle a failed agent result.

        Args:
            result: The failed agent result
            sub_task: The sub-task that failed
            is_blocking: Whether this sub-task blocks others

        Returns:
            FailureDecision with strategy and context
        """
        task_key = result.sub_task_id
        current_retries = self._retry_counts.get(task_key, 0)

        # Log the failure
        self._failure_log.append({
            "sub_task_id": task_key,
            "agent_type": result.agent_type.value,
            "error": result.error_message,
            "retry_count": current_retries,
        })

        # Infrastructure failures: parse retry_after and wait, don't burn retries.
        if self._is_rate_limit_error(result.error_message):
            wait_seconds = self._extract_retry_after_seconds(result.error_message)
            if wait_seconds > 0 and wait_seconds <= 120:
                # Reasonable wait time — ask the orchestrator to wait and retry
                reason = (
                    f"Provider rate limit reached. "
                    f"Waiting {wait_seconds}s before retry."
                )
                logger.info(f"Failure handler: rate limit on {task_key}, will wait {wait_seconds}s")
                return FailureDecision(
                    strategy=FailureStrategy.RETRY,
                    reason=reason,
                    enrichment=f"## Rate Limited\nPrevious call was rate-limited. Retry after wait.",
                    retry_count=current_retries,  # don't increment — this isn't a real failure
                    max_retries=self.max_retries,
                )
            # Too long to wait or can't parse → skip/escalate as before
            wait_hint = f"Retry after ~{wait_seconds}s. " if wait_seconds > 0 else ""
            reason = (
                f"Provider rate limit reached. {wait_hint}"
                f"Wait time too long or unparseable. Skipping."
            )
            if is_blocking:
                logger.warning(f"Failure handler: escalating {task_key} due to long rate limit")
                return FailureDecision(strategy=FailureStrategy.ESCALATE, reason=reason)
            logger.info(f"Failure handler: skipping {task_key} due to rate limit")
            return FailureDecision(strategy=FailureStrategy.SKIP, reason=reason)

        # Strategy 1: Retry with enriched brief
        if current_retries < self.max_retries:
            self._retry_counts[task_key] = current_retries + 1
            enrichment = self._build_enrichment(result, current_retries)

            logger.info(
                f"Failure handler: retry {current_retries + 1}/{self.max_retries} "
                f"for {task_key}"
            )
            output_preview = (result.output or "").strip().replace("\n", " ")[:200] or "N/A"
            logger.info(
                f"Retry reason for {task_key}: {result.error_message} | Output preview: {output_preview}"
            )

            return FailureDecision(
                strategy=FailureStrategy.RETRY,
                reason=f"Retry {current_retries + 1}/{self.max_retries}",
                retry_count=current_retries + 1,
                max_retries=self.max_retries,
                enrichment=enrichment,
            )

        # Strategy 2: Check if we can re-decompose
        if self._can_redecompose(sub_task):
            logger.info(f"Failure handler: re-decomposing {task_key}")
            return FailureDecision(
                strategy=FailureStrategy.REDECOMPOSE,
                reason="Max retries exceeded, attempting re-decomposition",
            )

        # Strategy 3: Escalate or skip
        if is_blocking:
            logger.warning(f"Failure handler: escalating {task_key} to human")
            return FailureDecision(
                strategy=FailureStrategy.ESCALATE,
                reason=(
                    f"Sub-task {task_key} failed after {self.max_retries} retries. "
                    f"Cannot re-decompose. Blocking other tasks. "
                    f"Error: {result.error_message}"
                ),
            )
        else:
            logger.info(f"Failure handler: skipping non-blocking {task_key}")
            return FailureDecision(
                strategy=FailureStrategy.SKIP,
                reason=f"Non-blocking sub-task {task_key} skipped after {self.max_retries} retries",
            )

    def _build_enrichment(self, result: AgentResult, retry_count: int) -> str:
        """Build enrichment context for retry based on failure details."""
        parts = [
            f"## Previous Attempt Failed (attempt {retry_count + 1})",
            f"Error: {result.error_message}",
        ]

        grounding_hint = self._extract_grounding_hint(result.error_message, result.error_trace)
        if grounding_hint:
            parts.extend(
                [
                    "",
                    "IMPORTANT: The previous attempt failed executable grounding.",
                    f"Grounding detail: {grounding_hint}",
                    "You MUST return a runnable result with a minimal smoke check.",
                    "For code tasks include:",
                    "1. Complete implementation",
                    "2. A tiny runnable self-check (or clearly callable function)",
                    "3. No syntax/runtime/import errors",
                ]
            )

        if result.error_trace:
            parts.append(f"Trace:\n```\n{result.error_trace[:500]}\n```")

        parts.append(
            "\nPlease address the above error in your next attempt. "
            "Think carefully about what went wrong and fix it."
        )

        return "\n".join(parts)

    def _can_redecompose(self, sub_task: SubTask) -> bool:
        """Check if a sub-task can be broken into smaller pieces."""
        # Heuristic: if description is long enough, it might be decomposable
        return len(sub_task.description) > 100

    @staticmethod
    def _extract_grounding_hint(error_message: str, error_trace: str) -> str:
        if "Executable grounding failed" not in (error_message or ""):
            return ""

        if not error_trace:
            return ""

        try:
            parsed = ast.literal_eval(error_trace)
        except Exception:
            return error_trace[:200]

        if not isinstance(parsed, dict):
            return str(parsed)[:200]

        layer2 = parsed.get("L2_executable", {})
        if isinstance(layer2, dict):
            err = layer2.get("stderr") or layer2.get("error") or layer2.get("stdout")
            if err:
                return str(err)[:200]

        return str(parsed)[:200]

    @property
    def failure_count(self) -> int:
        return len(self._failure_log)

    def get_failures(self) -> list[dict]:
        return self._failure_log.copy()

    @staticmethod
    def _is_rate_limit_error(error_message: str) -> bool:
        text = (error_message or "").lower()
        return "rate limit" in text or "rate_limit_exceeded" in text

    @staticmethod
    def _extract_retry_after_seconds(error_message: str) -> int:
        """Parse retry-after duration from rate limit error into seconds.

        Handles formats like:
          - "Please try again in 18m3.456s."
          - "Please try again in 3.5s."
          - "Please try again in 2m."
          - "Retry-After: 30"
        """
        import re

        text = error_message or ""

        # Try "Please try again in Xm Y.Zs" pattern (Groq/OpenAI)
        marker = "Please try again in "
        if marker in text:
            tail = text.split(marker, 1)[1]
            # Parse minutes and seconds
            minutes = 0
            seconds = 0
            m_match = re.search(r"(\d+)m", tail)
            s_match = re.search(r"([\d.]+)s", tail)
            if m_match:
                minutes = int(m_match.group(1))
            if s_match:
                seconds = int(float(s_match.group(1)))
            total = minutes * 60 + seconds
            return total if total > 0 else 30  # default 30s if parse fails

        # Try "Retry-After: N" header pattern
        ra_match = re.search(r"retry-after:\s*(\d+)", text, re.IGNORECASE)
        if ra_match:
            return int(ra_match.group(1))

        # Can't parse — return 0 to signal unparseable
        return 0
