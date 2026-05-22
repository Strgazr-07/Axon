"""Style verifier."""

from __future__ import annotations

from axon.accuracy.verifiers.base import LLMVerifier


class StyleVerifier(LLMVerifier):
    name = "style"
    focus = (
        "Check code/text quality: readability, idiomatic conventions, naming clarity, "
        "and maintainable structure without unnecessary verbosity."
    )
