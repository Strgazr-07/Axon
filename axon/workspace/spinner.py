"""Live spinner with typing animation for the Axon REPL.

Phase transitions animate by typing the new label character by character —
the same feel as Claude Code's thinking indicator. The braille frame keeps
spinning while the text types in, so it never looks frozen.
"""

from __future__ import annotations

import sys
import threading
import time

_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

_IS_TTY = sys.stdout.isatty()
_CYAN   = "\033[36m"  if _IS_TTY else ""
_DIM    = "\033[2m"   if _IS_TTY else ""
_RESET  = "\033[0m"   if _IS_TTY else ""
_CLEAR  = "\r\033[K"  if _IS_TTY else "\r"

# ms per character while typing a new phase label
_TYPE_INTERVAL_MS = 38
# ms between spinner frame ticks when idle
_IDLE_INTERVAL_MS = 80


class Spinner:
    """Thread-backed spinner with per-character typing animation on updates.

    Usage:
        spinner = Spinner()
        spinner.start("Searching codebase")
        spinner.update("Planning changes")   # types in smoothly
        spinner.stop()                       # clears line
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame = 0
        self._running = False
        self._thread: threading.Thread | None = None

        # Current displayed message (grows character by character)
        self._displayed = ""
        # Target message we're typing toward
        self._target = ""

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self, message: str = "Thinking") -> None:
        if self._running:
            self.update(message)
            return
        with self._lock:
            self._displayed = ""
            self._target    = message
            self._frame     = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update(self, message: str) -> None:
        """Switch to a new phase label — types in from the beginning."""
        with self._lock:
            self._target    = message
            self._displayed = ""   # restart typing

    def stop(self, final: str = "") -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=0.4)
            self._thread = None
        sys.stdout.write(_CLEAR)
        if final:
            sys.stdout.write(final + "\n")
        sys.stdout.flush()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        while self._running:
            with self._lock:
                frame   = _FRAMES[self._frame % len(_FRAMES)]
                target  = self._target
                shown   = self._displayed

            # Advance typing by one character if not yet complete
            if len(shown) < len(target):
                shown = target[: len(shown) + 1]
                with self._lock:
                    self._displayed = shown
                interval = _TYPE_INTERVAL_MS / 1000.0
            else:
                interval = _IDLE_INTERVAL_MS / 1000.0

            with self._lock:
                self._frame += 1

            line = f"{_CLEAR}{_CYAN}{frame}{_RESET} {_DIM}{shown}{_RESET}"
            sys.stdout.write(line)
            sys.stdout.flush()
            time.sleep(interval)


# Map session phase codes → human labels
PHASE_LABELS: dict[str, str] = {
    "inspect":       "Searching codebase",
    "plan":          "Planning changes",
    "verify":        "Verifying edits",
    "edit":          "Writing changes",
    "validate":      "Running validation",
    "diagnose":      "Diagnosing failure",
    "repair":        "Repairing",
    "critic":        "Critic reviewing diff",
    "critic-repair": "Applying critic fix",
    "summarize":     "Summarizing",
    "ask":           "Searching codebase",
    "thinking":      "Thinking",
}
