"""CLI shell helpers — professional UI for the Axon REPL.

Design principles:
  · One accent color (cyan) for brand chrome, semantic colors for status
  · Box drawing only where it adds structure, not as decoration
  · Compact vertical rhythm — no orphan blank lines
  · Content-first: the response text is always the largest visual element
"""

from __future__ import annotations

import os
import shlex
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from axon.workspace.models import AgentRunSummary, SessionHistoryEntry, ValidationCheck

InputFunc = Callable[[str], str]

# ── Color system ──────────────────────────────────────────────────────────────

_IS_TTY = hasattr(os, "get_terminal_size")

def _tty(code: str) -> str:
    return code if _IS_TTY else ""

C  = _tty("\033[36m")    # cyan  — brand / prompts / frames
G  = _tty("\033[32m")    # green — success
Y  = _tty("\033[33m")    # yellow / amber — warnings
R  = _tty("\033[31m")    # red — errors / reject
B  = _tty("\033[34m")    # blue — file paths
M  = _tty("\033[35m")    # magenta — critic / special
DIM = _tty("\033[2m")    # dim — secondary
BO  = _tty("\033[1m")    # bold
RS  = _tty("\033[0m")    # reset

# Semantic aliases
OK    = G
WARN  = Y
ERR   = R
FILE  = B
BRAND = C
SEC   = DIM   # secondary text

# ── Box drawing ───────────────────────────────────────────────────────────────

_TL = "╭"; _TR = "╮"; _BL = "╰"; _BR = "╯"; _H = "─"; _V = "│"


def _box(lines: list[str], width: int = 0, pad: int = 2) -> str:
    """Wrap lines in a rounded box. Width auto-fits if 0."""
    inner = max((len(l) for l in lines), default=0)
    w = max(width, inner) + pad * 2
    top = f"{BRAND}{_TL}{_H * w}{_TR}{RS}"
    bot = f"{BRAND}{_BL}{_H * w}{_BR}{RS}"
    rows = []
    for line in lines:
        padding = " " * (w - len(line))
        rows.append(f"{BRAND}{_V}{RS}{' ' * pad}{line}{padding}{' ' * pad}{BRAND}{_V}{RS}")
    return "\n".join([top, *rows, bot])


def _rule(label: str = "", width: int = 56) -> str:
    if label:
        rest = width - len(label) - 3
        return f"{SEC}─── {label} {'─' * max(rest, 0)}{RS}"
    return f"{SEC}{'─' * width}{RS}"


def _indent(text: str, spaces: int = 2) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line for line in text.splitlines())


# ── History / readline ───────────────────────────────────────────────────────


@dataclass
class ParsedCommand:
    name: str
    args: list[str]


def enable_history(history_path: Path) -> None:
    try:
        import atexit
        import readline
    except ImportError:
        return
    history_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        readline.read_history_file(str(history_path))
    except OSError:
        pass
    atexit.register(_write_history, history_path)


def _write_history(history_path: Path) -> None:
    try:
        import readline
    except ImportError:
        return
    try:
        readline.write_history_file(str(history_path))
    except OSError:
        return


def read_repl_input(
    input_func: InputFunc = input,
    *,
    prompt: str = "",
    continuation_prompt: str = "",
) -> str:
    # Build styled prompts. Wrap ANSI in \001..\002 for readline width accounting.
    def _wrap(code: str) -> str:
        return f"\001{code}\002" if _IS_TTY else code

    styled_prompt = f"\n{_wrap(C)} ❯{_wrap(RS)} "
    styled_cont   = f"  {_wrap(DIM)} ·{_wrap(RS)} "
    p   = prompt        or styled_prompt
    cp  = continuation_prompt or styled_cont

    first = input_func(p)
    if first is None:
        return ""
    lines = [first.rstrip()]
    while lines and lines[-1].endswith("\\"):
        lines[-1] = lines[-1][:-1].rstrip()
        lines.append(input_func(cp).rstrip())
    return "\n".join(line for line in lines if line is not None).strip()


def parse_command(raw: str) -> ParsedCommand:
    parts = shlex.split(raw, posix=True)
    if not parts:
        return ParsedCommand(name="", args=[])
    return ParsedCommand(name=parts[0].lower(), args=parts[1:])


# ── Banner ────────────────────────────────────────────────────────────────────


def format_banner(
    *,
    workspace: str,
    provider: str,
    model: str,
    mode: str,
    execution_mode: str,
    session_id: str,
    resolution_note: str,
    version: str = "0.1.0",
    budget: str = "",
    critic_enabled: bool = True,
) -> str:
    # Header box
    title_inner = f"  {BRAND}⬡{RS}  {BO}Axon{RS}  {SEC}v{version}{RS}"
    title_plain = f"  ⬡  Axon  v{version}"
    w = max(len(title_plain) + 4, 38)
    header = _box([title_plain], width=w - 4)
    # Replace plain text with colored version inside the box
    header = header.replace(title_plain, title_inner)

    # Info rows
    def row(label: str, value: str, color: str = "") -> str:
        lbl = f"{SEC}{label:<12}{RS}"
        val = f"{color}{value}{RS}" if color else value
        return f"  {lbl}  {val}"

    short_ws = _shorten_path(workspace, 55)
    mode_line = f"{mode}  {SEC}·{RS}  {execution_mode}  {SEC}·{RS}  {budget or 'balanced'}"
    if not critic_enabled:
        mode_line += f"  {SEC}· critic off{RS}"

    rows = [
        row("session", session_id, SEC),
        row("workspace", short_ws),
        row("model", f"{provider} / {model}", C),
        row("mode", mode_line),
    ]

    hint = f"  {SEC}Type your task, or {RS}{C}/help{RS}{SEC} for commands.{RS}"
    return "\n".join(["", header, "", *rows, "", hint, ""])


def _shorten_path(path: str, maxlen: int) -> str:
    if len(path) <= maxlen:
        return path
    parts = Path(path).parts
    if len(parts) <= 2:
        return path
    return "…/" + "/".join(parts[-2:])


# ── Help ──────────────────────────────────────────────────────────────────────


def format_help() -> str:
    sections: list[tuple[str, list[tuple[str, str]]]] = [
        ("Mode & Model", [
            ("/mode ask|plan|agent",              "Switch session mode"),
            ("/model <model>",                    "Switch model on current provider"),
            ("/model <provider> <model>",         "Switch provider and model"),
            ("/models",                           "List available models"),
            ("/providers",                        "List supported providers"),
        ]),
        ("Quality & Cost", [
            ("/accuracy fast|standard|thorough",  "Edit verification depth"),
            ("/budget economy|balanced|performance", "Model cost routing"),
            ("/critic on|off",                    "Toggle adversarial code review"),
        ]),
        ("Workspace", [
            ("/workspace <path>",                 "Switch workspace"),
            ("/execution-mode <mode>",            "git_worktree · sandbox_copy · live"),
            ("/files [query]",                    "List or search indexed files"),
            ("/show <path>",                      "Print file from working tree"),
        ]),
        ("Diff & Apply", [
            ("/diff [path]",                      "Show pending diff"),
            ("/approve",                          "Mark change set approved"),
            ("/apply [path[:hunks]]",             "Apply all or partial changes"),
            ("/reject",                           "Discard pending changes"),
        ]),
        ("Session", [
            ("/status",                           "Full session status"),
            ("/history [N]",                      "Recent conversation turns"),
            ("/checks",                           "Last validation results"),
            ("/resume [id|latest]",               "Resume a saved session"),
            ("/cost",                             "Token usage and cost"),
            ("/tiers",                            "Model tier usage breakdown"),
            ("/learn",                            "What Axon has learned about this repo"),
            ("/audit [N]",                        "Recent agent action log"),
            ("/memory list|add|recall",           "Manage memory rules"),
            ("/config",                           "Print saved config"),
            ("/exit",                             "Leave session"),
        ]),
    ]
    lines = [f"{BO}Commands{RS}", ""]
    for section, cmds in sections:
        lines.append(f"  {C}{section}{RS}")
        for cmd, desc in cmds:
            lines.append(f"  {cmd:<40}  {SEC}{desc}{RS}")
        lines.append("")
    return "\n".join(lines).rstrip()


# ── Summary output ────────────────────────────────────────────────────────────


def format_summary(summary: AgentRunSummary) -> str:
    mode = summary.mode.value
    lines: list[str] = []

    # ── Main response text ────────────────────────────────────────────────────
    output = summary.output.strip()
    if output:
        wrapped = _wrap_text(output, width=76, indent=2)
        lines.append(wrapped)

    # ── Agent-mode details ────────────────────────────────────────────────────
    if mode == "agent":
        lines.append("")

        # Changed files
        if summary.changed_files:
            lines.append(f"  {BO}Changed{RS}  {len(summary.changed_files)} file(s)")
            for i, f in enumerate(summary.changed_files):
                connector = "└" if i == len(summary.changed_files) - 1 else "├"
                lines.append(f"  {SEC}{connector}{RS}  {FILE}{f}{RS}")
        else:
            lines.append(f"  {SEC}No files changed.{RS}")

        # Ripple
        impact = summary.impact_report
        if impact and impact.related_files:
            n = len(impact.related_files)
            d = impact.ripple_depth or 1
            lines.append(f"  {SEC}Ripple    {n} downstream file(s) at depth {d}{RS}")

        lines.append("")

        # Validation checks
        checks = summary.validation_result.checks
        if checks:
            parts = []
            for ch in checks:
                icon = f"{OK}✓{RS}" if ch.status == "passed" else f"{ERR}✗{RS}"
                parts.append(f"{icon} {SEC}{ch.name}{RS}")
            lines.append(f"  Tests     {('  ').join(parts)}")

        # Critic verdict
        if summary.critic_verdict:
            v = summary.critic_verdict
            icon, color = {
                "approve": (f"{OK}✓{RS}", OK),
                "revise":  (f"{WARN}△{RS}", WARN),
                "reject":  (f"{ERR}✗{RS}", ERR),
            }.get(v, ("·", SEC))
            label = f"{color}{v.upper()}{RS}"
            conf = ""
            # parse confidence from critic_summary if present
            import re as _re
            m = _re.search(r"(\d+)%", summary.critic_summary or "")
            if m:
                conf = f"  {SEC}{m.group(1)}% confidence{RS}"
            lines.append(f"  Critic    {icon} {label}{conf}")

            # Critic issues
            for issue in summary.critic_issues[:4]:
                sev   = issue.get("severity", "")
                desc  = issue.get("description", "")
                sfile = issue.get("file", "")
                sev_color = ERR if sev == "blocker" else (WARN if sev == "concern" else SEC)
                file_tag = f" {FILE}{sfile}{RS}" if sfile else ""
                lines.append(f"    {sev_color}[{sev}]{RS}{file_tag}  {desc[:90]}")

        # Blocked reasons
        if summary.blocked_reasons:
            lines.append(f"  {WARN}Blocked{RS}")
            for r in summary.blocked_reasons[:4]:
                lines.append(f"    {SEC}{r[:100]}{RS}")

        lines.append("")

        # Action hint
        if summary.requires_apply:
            lines.append(
                f"  {SEC}/diff{RS} to review  ·  {SEC}/apply{RS} to apply  ·  {SEC}/reject{RS} to discard"
            )
        elif summary.changed_files and summary.approval_state.value == "applied":
            lines.append(f"  {OK}Changes applied.{RS}")

    # ── Divider ───────────────────────────────────────────────────────────────
    return "\n".join(lines)


def _wrap_text(text: str, width: int = 76, indent: int = 2) -> str:
    """Word-wrap text preserving existing paragraph breaks."""
    prefix = " " * indent
    paragraphs = text.split("\n\n")
    wrapped = []
    for para in paragraphs:
        # Preserve code blocks / indented lines verbatim
        if para.startswith("    ") or para.startswith("```"):
            wrapped.append(textwrap.indent(para, prefix))
        else:
            collapsed = " ".join(para.split("\n"))
            wrapped.append(textwrap.fill(collapsed, width=width, initial_indent=prefix, subsequent_indent=prefix))
    return "\n\n".join(wrapped)


# ── Status ────────────────────────────────────────────────────────────────────


def format_status_detail(session: object) -> str:
    base = session.status() if hasattr(session, "status") else ""
    record = getattr(session, "record", None)
    if record is None:
        return base or "No session loaded."

    lines = [base]

    attempts = list(getattr(record, "attempts", []))
    if attempts:
        lines += ["", f"  {SEC}Recent attempts{RS}"]
        for attempt in attempts[-5:]:
            lines.append(f"  {SEC}#{attempt.attempt_index}{RS}  {attempt.phase:<14}  {attempt.summary[:100]}")

    checks = list(getattr(record, "checks", []))
    if checks:
        lines += ["", f"  {SEC}Last checks{RS}"]
        for ch in checks[-5:]:
            icon = f"{OK}✓{RS}" if ch.status == "passed" else f"{ERR}✗{RS}"
            lines.append(f"  {icon}  {ch.name}")

    pending = getattr(record, "pending_change_set", None)
    if pending is not None and pending.changed_files:
        lines += ["", f"  {SEC}Pending  {len(pending.changed_files)} file(s)  approval={pending.approval_state.value}{RS}"]

    return "\n".join(item for item in lines if item is not None)


# ── Misc ──────────────────────────────────────────────────────────────────────


def format_history(entries: list[SessionHistoryEntry]) -> str:
    if not entries:
        return f"  {SEC}No history yet.{RS}"
    lines = []
    for e in entries:
        role_color = C if e.role == "user" else SEC
        lines.append(f"  {role_color}{e.role:<10}{RS}  {e.content[:160]}")
    return "\n".join(lines)


def format_checks(checks: list[ValidationCheck]) -> str:
    if not checks:
        return f"  {SEC}No checks recorded.{RS}"
    lines = []
    for ch in checks:
        icon = f"{OK}✓{RS}" if ch.status == "passed" else f"{ERR}✗{RS}"
        suffix = f"  {SEC}exit={ch.exit_code}{RS}" if ch.exit_code is not None else ""
        lines.append(f"  {icon}  {ch.name}{suffix}")
    return "\n".join(lines)


def format_file_list(paths: list[str]) -> str:
    if not paths:
        return f"  {SEC}No files matched.{RS}"
    return "\n".join(f"  {FILE}{p}{RS}" for p in paths)


def format_recent_sessions(records: list[object]) -> str:
    if not records:
        return f"  {SEC}No saved sessions.{RS}"
    lines = []
    for r in records:
        lines.append(
            f"  {C}{r.session_id}{RS}  {SEC}{r.mode.value}  {r.provider.value}  {r.model}{RS}\n"
            f"    {r.workspace_path}"
        )
    return "\n".join(lines)


def format_error(exc: BaseException, *, debug: bool = False) -> str:
    if debug:
        import traceback as _tb
        return "\n".join([
            f"  {ERR}✗  {type(exc).__name__}: {exc}{RS}",
            "",
            _tb.format_exc().strip(),
        ])
    return (
        f"  {ERR}✗  {exc}{RS}\n"
        f"  {SEC}Set AXON_DEBUG=1 for the full trace.{RS}"
    )
