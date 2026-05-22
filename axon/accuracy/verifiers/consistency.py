"""Consistency verifier."""

from __future__ import annotations

from axon.accuracy.verifiers.base import LLMVerifier


class ConsistencyVerifier(LLMVerifier):
    name = "consistency"
    focus = (
        "Check internal consistency: no contradictions, output aligns with the stated task, "
        "and code/comments/examples agree with each other."
    )
