"""
Self-Repair Engine — fix code outputs using execution error feedback.

Research shows self-repair with error feedback achieves 2-3x the accuracy
improvement of blind re-sampling (CISC voting) at lower token cost, because
it uses the deterministic error signal rather than hoping for a different
random sample.

Flow:
    1. L2 reports a code failure with error message
    2. Self-repair sends the code + error back to the model
    3. Model produces a fixed version
    4. L2 re-runs the fixed code
    5. Repeat up to max_attempts times
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RepairResult:
    """Result of a self-repair attempt."""

    repaired: bool
    final_code: str
    attempts_used: int
    errors_encountered: list[str]
    original_code: str


REPAIR_SYSTEM_PROMPT = (
    "You are a code repair specialist. You receive broken Python code "
    "and the exact error it produced. Your ONLY job is to fix the code "
    "so it runs without errors.\n\n"
    "Rules:\n"
    "1. Output ONLY the corrected Python code, nothing else.\n"
    "2. Do NOT wrap in markdown fences.\n"
    "3. Do NOT add explanations or comments about the fix.\n"
    "4. Keep the same function/class names and signatures.\n"
    "5. Fix ONLY the specific error — do not refactor or restructure.\n"
)

REPAIR_PROMPT_TEMPLATE = (
    "The following Python code has an error:\n\n"
    "```python\n{code}\n```\n\n"
    "Error message:\n```\n{error}\n```\n\n"
    "Output the corrected Python code that fixes this error. "
    "Output ONLY the raw Python code, no markdown fences, no explanation."
)


class SelfRepairEngine:
    """Repair code outputs using execution error feedback.

    Integrates with L2 (ExecutableGrounder) to create a repair loop:
    code → L2 → error → repair prompt → fixed code → L2 → ...

    This is more effective than CISC voting for code because:
    - Uses the actual error signal (deterministic, specific)
    - Costs 1 LLM call per attempt (vs 3-12 for CISC)
    - Fixes the exact problem rather than re-rolling randomly
    """

    def __init__(
        self,
        model=None,
        max_attempts: int = 2,
    ) -> None:
        self._model = model
        self.max_attempts = max_attempts

    async def repair(
        self,
        code: str,
        error: str,
        *,
        task_context: str = "",
    ) -> RepairResult:
        """Attempt to repair code using the error message.

        Args:
            code: The broken code
            error: The error message from L2 execution
            task_context: Optional context about what the code should do

        Returns:
            RepairResult with the fixed code (or original if repair failed)
        """
        if self._model is None:
            return RepairResult(
                repaired=False,
                final_code=code,
                attempts_used=0,
                errors_encountered=[error],
                original_code=code,
            )

        from axon.accuracy.layer2_executable import ExecutableGrounder

        grounder = ExecutableGrounder()
        current_code = code
        errors: list[str] = [error]

        for attempt in range(self.max_attempts):
            logger.info(
                "Self-repair attempt %d/%d for error: %s",
                attempt + 1,
                self.max_attempts,
                error[:120],
            )

            # Ask model to fix the code
            prompt = REPAIR_PROMPT_TEMPLATE.format(
                code=current_code,
                error=errors[-1],
            )
            if task_context:
                prompt = f"Context: {task_context}\n\n{prompt}"

            try:
                result = await self._model.call(
                    prompt=prompt,
                    system=REPAIR_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_tokens=2048,
                )
                fixed_code = self._extract_code(result.content)
            except Exception as exc:
                logger.warning("Self-repair model call failed: %s", exc)
                errors.append(str(exc))
                continue

            # Validate the fixed code with L2
            from axon.protocol.brief import OutputType

            grounding = await grounder.ground(fixed_code, OutputType.CODE)
            if grounding.passed:
                logger.info(
                    "Self-repair succeeded on attempt %d", attempt + 1
                )
                return RepairResult(
                    repaired=True,
                    final_code=fixed_code,
                    attempts_used=attempt + 1,
                    errors_encountered=errors,
                    original_code=code,
                )

            # Collect new error for next attempt
            new_error = grounding.error or grounding.stderr or "Unknown execution error"
            errors.append(new_error)
            current_code = fixed_code

        logger.info(
            "Self-repair exhausted %d attempts, returning best effort",
            self.max_attempts,
        )
        return RepairResult(
            repaired=False,
            final_code=current_code,
            attempts_used=self.max_attempts,
            errors_encountered=errors,
            original_code=code,
        )

    @staticmethod
    def _extract_code(raw: str) -> str:
        """Extract raw Python code from model output."""
        text = raw.strip()
        # Remove markdown fences if present
        fence = re.search(
            r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE
        )
        if fence:
            return fence.group(1).strip()
        return text
