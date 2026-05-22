"""Correctness verifier."""

from __future__ import annotations

from axon.accuracy.verifiers.base import LLMVerifier


class CorrectnessVerifier(LLMVerifier):
    name = "correctness"
    focus = (
        "Check whether the output actually solves the requested task and is logically "
        "correct for representative and edge-case inputs."
    )
