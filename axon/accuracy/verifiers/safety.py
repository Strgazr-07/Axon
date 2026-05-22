"""Safety verifier."""

from __future__ import annotations

from axon.accuracy.verifiers.base import LLMVerifier


class SafetyVerifier(LLMVerifier):
    name = "safety"
    focus = (
        "Check for unsafe patterns: command/code injection vectors, insecure defaults, "
        "secrets leakage, unsafe shell/database operations, and dangerous file handling."
    )
