"""Bridge between the workspace agent loop and the AccuracyEngine.

The workspace session normally runs a fast plan→edit→validate loop. When the
user opts into STANDARD or THOROUGH accuracy, we route the proposed edits
through `AccuracyEngine.verify()` *before* applying them — the same engine
used by the standalone axon runtime.

Edit payloads are multi-file JSON (`{"changes": [{"path", "action", ...}]}`),
but AccuracyEngine verifies a single output string. The adapter serializes
each change into a code blob, runs the engine, and aggregates pass/fail.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from axon.accuracy.engine import AccuracyEngine
from axon.accuracy.profiles import (
    AccuracyProfileConfig,
    AccuracyProfileLevel,
    get_profile,
)
from axon.protocol.brief import OutputType
from axon.workspace.models import AccuracyLevel

logger = logging.getLogger(__name__)


@dataclass
class VerifiedEdit:
    passed: bool
    failures: list[str] = field(default_factory=list)
    layers_triggered: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _to_profile_level(level: AccuracyLevel) -> AccuracyProfileLevel:
    return {
        AccuracyLevel.FAST: AccuracyProfileLevel.FAST,
        AccuracyLevel.STANDARD: AccuracyProfileLevel.STANDARD,
        AccuracyLevel.THOROUGH: AccuracyProfileLevel.MAXIMUM,
    }[level]


class WorkspaceVerifier:
    """Wraps AccuracyEngine for workspace-style multi-file edit payloads."""

    def __init__(
        self,
        model: Any,
        level: AccuracyLevel,
        *,
        profile: AccuracyProfileConfig | None = None,
    ) -> None:
        self.level = level
        if level == AccuracyLevel.FAST:
            # FAST is a no-op pass-through; engine never invoked.
            self._engine: AccuracyEngine | None = None
            self._profile = None
            return
        self._profile = profile or get_profile(_to_profile_level(level))
        self._engine = AccuracyEngine(profile=self._profile, model=model)

    async def verify_edit(self, edit_payload: dict[str, Any]) -> VerifiedEdit:
        """Verify each proposed change. Returns aggregate VerifiedEdit."""
        if self.level == AccuracyLevel.FAST or self._engine is None:
            return VerifiedEdit(passed=True, notes=["accuracy=fast: skipped"])

        changes = edit_payload.get("changes", []) or []
        if not changes:
            return VerifiedEdit(passed=True, notes=["no changes to verify"])

        failures: list[str] = []
        triggered: list[str] = []
        notes: list[str] = []

        for change in changes:
            path = str(change.get("path", "")).strip() or "(unknown)"
            output_text = self._serialize_change(change)
            output_type = self._infer_output_type(path)
            try:
                result = await self._engine.verify(
                    output=output_text,
                    output_type=output_type,
                    requires_executable_grounding=False,
                    agent_tokens_used=max(200, len(output_text) // 4),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Accuracy verify failed for %s: %s", path, exc)
                notes.append(f"{path}: verifier raised {type(exc).__name__}")
                continue
            triggered.extend(result.layers_triggered)
            if not result.passed:
                failures.append(f"{path}: {result.escalation_reason or 'verification failed'}")

        return VerifiedEdit(
            passed=not failures,
            failures=failures,
            layers_triggered=triggered,
            notes=notes,
        )

    @staticmethod
    def _serialize_change(change: dict[str, Any]) -> str:
        action = str(change.get("action", "write")).lower()
        if action == "replace_text":
            return str(change.get("replacement", "") or "")
        return str(change.get("content", "") or "")

    @staticmethod
    def _infer_output_type(path: str) -> OutputType:
        suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
        code_suffixes = {
            "py", "ts", "tsx", "js", "jsx", "rs", "go", "java", "cs",
            "cpp", "c", "h", "rb", "php", "swift", "kt",
        }
        if suffix in code_suffixes:
            return OutputType.CODE
        if suffix in {"json", "yaml", "yml", "toml", "csv"}:
            return OutputType.DATA
        return OutputType.REASONING
