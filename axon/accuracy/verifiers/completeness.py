"""Completeness verifier."""

from __future__ import annotations

from axon.accuracy.verifiers.base import LLMVerifier


class CompletenessVerifier(LLMVerifier):
    name = "completeness"
    focus = (
        "Check whether all requested requirements are covered, including required outputs, "
        "constraints, and obvious acceptance criteria."
    )
