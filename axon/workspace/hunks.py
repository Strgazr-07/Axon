"""Lightweight unified-diff parser and selective hunk reverter.

Pure stdlib (no `unidiff` dependency). Used by the workspace CLI to support
per-file diff filtering and partial hunk apply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(?P<old_start>\d+)(?:,(?P<old_count>\d+))?"
    r"\s+\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))?\s+@@"
)


@dataclass
class Hunk:
    index: int  # 1-based, per-file
    header: str
    body: list[str] = field(default_factory=list)
    old_start: int = 0
    old_count: int = 0
    new_start: int = 0
    new_count: int = 0

    @property
    def old_lines(self) -> list[str]:
        out: list[str] = []
        for line in self.body:
            if line.startswith("-"):
                out.append(line[1:])
            elif line.startswith(" "):
                out.append(line[1:])
        return out

    @property
    def new_lines(self) -> list[str]:
        out: list[str] = []
        for line in self.body:
            if line.startswith("+"):
                out.append(line[1:])
            elif line.startswith(" "):
                out.append(line[1:])
        return out


@dataclass
class FileDiff:
    path: str
    header_lines: list[str] = field(default_factory=list)
    hunks: list[Hunk] = field(default_factory=list)

    def render(self) -> str:
        lines = list(self.header_lines)
        for hunk in self.hunks:
            lines.append(hunk.header)
            lines.extend(hunk.body)
        return "\n".join(lines).rstrip() + ("\n" if lines else "")


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse a unified diff into per-file structures with numbered hunks.

    Handles both `git diff` style (with diff --git / +++ / --- headers) and
    plain unified diffs (only --- / +++).
    """
    if not diff_text or not diff_text.strip():
        return []

    files: list[FileDiff] = []
    current: FileDiff | None = None
    current_hunk: Hunk | None = None
    pending_header: list[str] = []

    for raw_line in diff_text.splitlines():
        line = raw_line

        if line.startswith("diff --git"):
            if current is not None:
                files.append(current)
            current = None
            current_hunk = None
            pending_header = [line]
            continue

        if line.startswith("--- "):
            pending_header.append(line)
            continue

        if line.startswith("+++ "):
            pending_header.append(line)
            target = line[4:].strip()
            if target.startswith("b/"):
                target = target[2:]
            if target == "/dev/null":
                target = ""
            if current is not None:
                files.append(current)
            current = FileDiff(path=target, header_lines=list(pending_header))
            pending_header = []
            current_hunk = None
            continue

        match = _HUNK_HEADER_RE.match(line)
        if match:
            if current is None:
                current = FileDiff(path="(unknown)", header_lines=list(pending_header))
                pending_header = []
            current_hunk = Hunk(
                index=len(current.hunks) + 1,
                header=line,
                old_start=int(match.group("old_start")),
                old_count=int(match.group("old_count") or 1),
                new_start=int(match.group("new_start")),
                new_count=int(match.group("new_count") or 1),
            )
            current.hunks.append(current_hunk)
            continue

        if current_hunk is not None and (
            line.startswith("+")
            or line.startswith("-")
            or line.startswith(" ")
            or line == ""
        ):
            current_hunk.body.append(line if line else " ")
            continue

        if current is not None:
            current.header_lines.append(line)

    if current is not None:
        files.append(current)
    return files


def filter_diff_by_path(diff_text: str, target_path: str) -> str:
    """Return the diff restricted to a single file path (b-side)."""
    parsed = parse_unified_diff(diff_text)
    matched = [f for f in parsed if f.path == target_path]
    return "\n".join(f.render() for f in matched)


def parse_hunk_selector(spec: str) -> tuple[str, list[int] | None]:
    """Parse a `<path>` or `<path>:1,3,5` selector.

    Returns (path, indices) where indices is None for "all hunks".
    Accepts ranges like `1-3` and comma-separated lists.
    """
    if ":" not in spec:
        return spec.strip(), None
    path, _, indices_part = spec.partition(":")
    indices: list[int] = []
    for chunk in indices_part.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start, _, end = chunk.partition("-")
            try:
                indices.extend(range(int(start), int(end) + 1))
            except ValueError:
                continue
        else:
            try:
                indices.append(int(chunk))
            except ValueError:
                continue
    return path.strip(), sorted(set(indices))


def revert_hunks_in_working_file(
    working_file: Path,
    file_diff: FileDiff,
    hunks_to_revert: list[int],
) -> bool:
    """Revert the given (1-based) hunks in `working_file` so they're undone.

    The working file currently reflects all hunks applied (post-agent state).
    For each hunk we want to drop, splice out its "+/space" region and put
    back the original "-/space" region. Hunks are processed in reverse order
    so earlier line numbers stay accurate.

    Returns True on success, False if the file is missing or any hunk's
    expected post-apply slice doesn't match (best-effort safety check).
    """
    if not working_file.exists() or not working_file.is_file():
        return False

    text = working_file.read_text(encoding="utf-8")
    keep_trailing_newline = text.endswith("\n")
    lines = text.split("\n")
    if keep_trailing_newline and lines and lines[-1] == "":
        lines.pop()

    targets = sorted(
        (h for h in file_diff.hunks if h.index in hunks_to_revert),
        key=lambda h: h.new_start,
        reverse=True,
    )

    for hunk in targets:
        new_start_idx = max(hunk.new_start - 1, 0)
        new_end_idx = new_start_idx + hunk.new_count
        if new_end_idx > len(lines) + 1:
            return False
        # Best-effort verification: ensure current file content matches
        # what the hunk says should be there.
        actual_slice = lines[new_start_idx:new_end_idx]
        expected_new = hunk.new_lines
        if [s.rstrip("\r") for s in actual_slice] != [s.rstrip("\r") for s in expected_new]:
            # Drift — refuse to revert this hunk to avoid corruption.
            return False
        lines[new_start_idx:new_end_idx] = hunk.old_lines

    new_text = "\n".join(lines)
    if keep_trailing_newline:
        new_text += "\n"
    working_file.write_text(new_text, encoding="utf-8")
    return True
