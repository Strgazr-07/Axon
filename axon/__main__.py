"""
axon CLI.

Product path:
    python -m axon chat --workspace .
    python -m axon run --workspace . --mode ask "Where is auth wired?"
    python -m axon run --workspace . --mode agent "Add rate limiting to login"

Legacy path:
    python -m axon run "plain task without workspace"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from axon.workspace import ConfigManager, ExecutionMode, AxonSession, ProviderProfile, SessionMode, WorkspaceSessionConfig
from axon.workspace.config import app_data_dir, format_cost_hint
from axon.workspace.models import AccuracyLevel, ModelBudget
from axon.workspace.spinner import PHASE_LABELS, Spinner
from axon.workspace.wizard import needs_first_time_setup, run_first_time_setup
from axon.workspace.shell import (
    enable_history,
    format_banner,
    format_checks,
    format_error,
    format_file_list,
    format_help,
    format_history,
    format_recent_sessions,
    format_status_detail,
    format_summary,
    parse_command,
    read_repl_input,
)

_DEBUG = os.environ.get("axon_DEBUG", "").strip().lower() in {"1", "true", "yes"}
logging.basicConfig(level=logging.DEBUG if _DEBUG else logging.WARNING)
# Suppress noisy provider/transport logs unless debugging.
if not _DEBUG:
    for noisy in ("LiteLLM", "litellm", "httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def _package_version() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("axon")
    except Exception:
        return "0.1.0"


@dataclass
class SessionState:
    workspace: str
    provider: ProviderProfile
    model: str | None
    mode: SessionMode
    execution_mode: ExecutionMode
    allow_web: bool
    accuracy_level: AccuracyLevel = AccuracyLevel.FAST
    model_budget: ModelBudget = ModelBudget.BALANCED
    enable_critic: bool = True


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="axon",
        description="axon - workspace coding agent",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"axon {_package_version()}",
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start the dashboard server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", default=8000, type=int)
    p_serve.add_argument("--model", default=None)
    p_serve.add_argument("--reload", action="store_true")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workspace", default=None, help="Workspace folder")
    common.add_argument("--provider", default="ollama", choices=[item.value for item in ProviderProfile])
    common.add_argument("--model", default=None)
    common.add_argument("--mode", default="ask", choices=[item.value for item in SessionMode])
    common.add_argument(
        "--execution-mode",
        default="git_worktree",
        choices=[item.value for item in ExecutionMode],
    )
    common.add_argument(
        "--accuracy",
        default="fast",
        choices=[item.value for item in AccuracyLevel],
        help="Workspace accuracy level: fast (default), standard, thorough.",
    )
    common.add_argument(
        "--budget",
        default="balanced",
        choices=[item.value for item in ModelBudget],
        help=(
            "Model budget: balanced (default) routes cheap/standard/powerful models "
            "per operation tier. economy uses the cheapest model for everything. "
            "performance uses the best model for everything."
        ),
    )
    common.add_argument("--no-critic", action="store_true", help="Disable the adversarial critic agent.")
    common.add_argument("--allow-web", action="store_true")

    p_chat = sub.add_parser("chat", parents=[common], help="Start an interactive coding session")
    p_chat.add_argument("--resume", default=None, help="Resume a saved session id or use 'latest'")

    p_run = sub.add_parser("run", parents=[common], help="Run one prompt")
    p_run.add_argument("task", help="Task description")
    p_run.add_argument(
        "--mesh-accuracy",
        default="FAST",
        choices=["FAST", "STANDARD", "HIGH", "MAXIMUM"],
        help="Standalone-mesh accuracy profile (used only when no --workspace).",
    )
    p_run.add_argument("--resume", default=None, help="Resume a saved session id or use 'latest'")

    p_resume = sub.add_parser("resume", parents=[common], help="Resume a saved workspace session")
    p_resume.add_argument("session_id", nargs="?", default="latest")

    sub.add_parser("models", parents=[common], help="List available models for a provider")
    sub.add_parser("providers", help="List supported providers")
    sub.add_parser("config", help="Show resolved CLI config")

    p_mcp = sub.add_parser(
        "mcp",
        help="Launch the MCP (Model Context Protocol) server over stdio",
    )
    p_mcp.add_argument(
        "--workspace",
        default=None,
        help="Pre-bind the server to this workspace path (optional).",
    )

    args = parser.parse_args()

    if args.command == "serve":
        _serve(args)
    elif args.command == "chat":
        asyncio.run(_chat(args))
    elif args.command == "run":
        asyncio.run(_run(args))
    elif args.command == "resume":
        asyncio.run(_resume(args))
    elif args.command == "models":
        _models(args)
    elif args.command == "providers":
        _providers()
    elif args.command == "config":
        _config()
    elif args.command == "mcp":
        try:
            from axon.mcp import run_stdio
        except ImportError as exc:
            print(
                "MCP server requires the optional [mcp] extra:\n"
                "  pip install axon[mcp]\n"
                f"({exc})"
            )
            return
        run_stdio(default_workspace=args.workspace)
    else:
        parser.print_help()


def _serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except ImportError:
        print("ERROR: uvicorn not installed. Run: pip install 'axon[server]'")
        sys.exit(1)

    import os

    if args.model:
        os.environ["axon_MODEL"] = args.model

    url = f"http://{args.host}:{args.port}"
    print("\n  axon Dashboard\n")
    print(f"  Dashboard : {url}")
    print(f"  API       : {url}/api")
    print(f"  OpenAI    : {url}/v1/chat/completions")
    print(f"  Model     : {args.model or os.getenv('axon_MODEL', 'groq/llama-3.3-70b-versatile')}")
    print("\n  Press Ctrl+C to stop\n")

    uvicorn.run(
        "axon.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="warning",
    )


async def _run(args: argparse.Namespace) -> None:
    if args.workspace or args.resume:
        session = _build_or_resume_session(args)
        spinner = Spinner()
        session.set_progress_callback(
            lambda phase: spinner.update(PHASE_LABELS.get(phase, phase + "..."))
        )
        spinner.start(PHASE_LABELS.get("inspect", "Thinking..."))
        try:
            try:
                summary = await session.run(args.task)
            except Exception as exc:  # noqa: BLE001
                spinner.stop()
                print()
                print(format_error(exc, debug=_DEBUG))
                sys.exit(1)
            spinner.stop()
            print()
            print(format_summary(summary))
            print()
        finally:
            session.set_progress_callback(None)
            session.close()
        return

    from axon.mesh import axon
    from axon.accuracy.profiles import AccuracyProfileLevel

    level = AccuracyProfileLevel[args.mesh_accuracy]
    mesh = axon(model=args.model, accuracy_level=level)
    sep = "-" * 60
    print(f"\nRunning task on {args.model} (accuracy={args.mesh_accuracy})...\n{sep}")
    result = await mesh.run(args.task)
    print(f"\n{sep}")
    print(f"Status  : {result.status.value}")
    print(f"Tokens  : {result.total_tokens:,}")
    print(f"Cost    : ${result.total_cost_usd:.6f}")
    print(f"Time    : {result.wall_time_ms:.0f}ms")
    print(f"Agents  : {result.agents_used}")
    print(f"Batches : {result.batches_executed}")
    print(f"\n{sep}\n{result.output}")


async def _resume(args: argparse.Namespace) -> None:
    session = _build_or_resume_session(args)
    try:
        await _repl_loop(session, _build_state_from_session(session))
    finally:
        session.close()


async def _chat(args: argparse.Namespace) -> None:
    session = _build_or_resume_session(args)
    try:
        await _repl_loop(session, _build_state_from_session(session))
    finally:
        session.close()


async def _repl_loop(session: AxonSession, state: SessionState) -> None:
    enable_history(app_data_dir() / "history" / "repl.txt")
    print(
        format_banner(
            workspace=state.workspace,
            provider=state.provider.value,
            model=session.model.model,
            mode=state.mode.value,
            execution_mode=state.execution_mode.value,
            session_id=session.session_id,
            resolution_note=session.resolution_note,
            version=_package_version(),
            budget=state.model_budget.value,
            critic_enabled=state.enable_critic,
        )
    )

    while True:
        try:
            raw = read_repl_input()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\nInterrupted. Use /exit to leave the session.")
            continue

        if not raw:
            continue
        if raw.startswith("/"):
            should_exit, session, state = _handle_slash_command(raw, session, state)
            if should_exit:
                break
            continue

        spinner = Spinner()
        session.set_progress_callback(
            lambda phase: spinner.update(PHASE_LABELS.get(phase, phase + "..."))
        )
        spinner.start(PHASE_LABELS.get("inspect", "Thinking..."))
        try:
            summary = await session.run(raw)
        except KeyboardInterrupt:
            spinner.stop()
            print("\nInterrupted.")
            continue
        except Exception as exc:  # noqa: BLE001 - top-level user surface
            spinner.stop()
            print()
            print(format_error(exc, debug=_DEBUG))
            print()
            continue
        finally:
            session.set_progress_callback(None)
        spinner.stop()
        print()
        print(format_summary(summary))
        print()


def _handle_slash_command(
    raw: str,
    session: AxonSession,
    state: SessionState,
) -> tuple[bool, AxonSession, SessionState]:
    parsed = parse_command(raw)
    command = parsed.name
    args = parsed.args

    if command == "/exit":
        return True, session, state

    if command == "/help":
        print(format_help())
        return False, session, state

    if command == "/mode":
        if args:
            state.mode = SessionMode(args[0])
            session.config.mode = state.mode
        print(f"Mode: {state.mode.value}")
        return False, session, state

    if command == "/model":
        if len(args) == 1:
            state.model = args[0]
        elif len(args) >= 2:
            state.provider = ProviderProfile(args[0])
            state.model = " ".join(args[1:])
        session.close()
        session = _build_session(state)
        print(f"Provider/Model: {state.provider.value} / {session.model.model}")
        print(session.resolution_note)
        print(format_cost_hint(state.provider, session.model.model))
        return False, session, state

    if command == "/models":
        print(format_file_list(session.list_available_models()))
        return False, session, state

    if command == "/providers":
        print(format_file_list(session.list_providers()))
        return False, session, state

    if command == "/workspace":
        if args:
            state.workspace = _resolve_workspace(" ".join(args))
            session.close()
            session = _build_session(state)
        print(f"Workspace: {state.workspace}")
        return False, session, state

    if command == "/execution-mode":
        if args:
            state.execution_mode = ExecutionMode(args[0])
            session.close()
            session = _build_session(state)
        print(f"Execution: {state.execution_mode.value}")
        return False, session, state

    if command == "/config":
        manager = ConfigManager()
        config = manager.load()
        print(f"Config path: {manager.path}")
        print(json.dumps(config.model_dump(mode='json'), indent=2))
        return False, session, state

    if command == "/status":
        print(format_status_detail(session))
        return False, session, state

    if command == "/accuracy":
        if not args:
            print(f"Accuracy: {state.accuracy_level.value}")
            print("Usage: /accuracy <fast|standard|thorough>")
            return False, session, state
        try:
            level = AccuracyLevel(args[0].lower())
        except ValueError:
            print(f"Unknown accuracy level: {args[0]}. Use fast|standard|thorough.")
            return False, session, state
        state.accuracy_level = level
        session.config.accuracy_level = level
        print(f"Accuracy: {level.value}")
        return False, session, state

    if command == "/history":
        limit = int(args[0]) if args else 12
        print(format_history(session.get_history(limit)))
        return False, session, state

    if command == "/checks":
        print(format_checks(session.get_checks()))
        return False, session, state

    if command == "/files":
        query = " ".join(args)
        print(format_file_list(session.list_files(query, limit=20)))
        return False, session, state

    if command in {"/show", "/open"}:
        if not args:
            print("Usage: /show <relative/path>")
            return False, session, state
        print(session.show_file(" ".join(args)))
        return False, session, state

    if command == "/diff":
        target = " ".join(args).strip() or None
        diff = session.get_diff(target)
        print(diff or "No diff available.")
        return False, session, state

    if command == "/approve":
        print(f"Approval: {session.approve().value}")
        return False, session, state

    if command == "/apply":
        force = False
        if args and args[-1] == "--force":
            force = True
            args = args[:-1]
        try:
            findings = session.safety_review()
        except Exception:  # noqa: BLE001
            findings = []
        if findings:
            print("Safety review of pending diff:")
            for f in findings:
                tag = "[BLOCK]" if f["level"] == "blocker" else "[warn] "
                where = f" ({f['file']})" if f["file"] else ""
                print(f"  {tag} {f['message']}{where}")
            blockers = [f for f in findings if f["level"] == "blocker"]
            if blockers and not force:
                print(
                    f"\n{len(blockers)} blocker(s) detected. Re-run with "
                    "'/apply --force' (or '/apply <path> --force') to override."
                )
                return False, session, state
        if args:
            from axon.workspace.hunks import parse_hunk_selector

            spec = " ".join(args)
            file_path, indices = parse_hunk_selector(spec)
            if not file_path:
                print("Usage: /apply <path>[:hunk_indices]")
                return False, session, state
            try:
                if indices is None:
                    # Whole-file apply: keep behavior simple by routing through
                    # apply_partial with all hunks selected.
                    full_diff = session.get_diff(file_path)
                    from axon.workspace.hunks import parse_unified_diff

                    files = parse_unified_diff(full_diff)
                    if not files:
                        print(f"No pending changes for: {file_path}")
                        return False, session, state
                    indices = [h.index for h in files[0].hunks]
                changed = session.apply_partial(file_path, indices)
            except Exception as exc:  # noqa: BLE001
                print(format_error(exc, debug=_DEBUG))
                return False, session, state
            print(
                f"Partial apply on {file_path}: hunks {indices}."
                if changed
                else "No changes applied."
            )
            if changed:
                print(format_file_list(changed))
            return False, session, state
        changed = session.apply()
        print("Applied changes to workspace." if changed else "No pending changes.")
        if changed:
            print(format_file_list(changed))
        return False, session, state

    if command in {"/reject", "/discard"}:
        print(f"Approval: {session.reject().value}")
        return False, session, state

    if command == "/resume":
        target = args[0] if args else "latest"
        resumed = _resume_session(target, state.workspace)
        if resumed is None:
            print(f"Could not resume session: {target}")
            return False, session, state
        session.close()
        session = resumed
        state = _build_state_from_session(session)
        print(f"Resumed {session.session_id}")
        print(session.status())
        return False, session, state

    if command == "/cost":
        model = getattr(session, "model", None)
        total_tokens = int(getattr(model, "total_tokens_used", 0) or 0)
        total_cost = float(getattr(model, "total_cost_usd", 0.0) or 0.0)
        model_name = getattr(model, "model", "?")
        print(f"Session: {session.session_id}")
        print(f"Model:   {model_name}")
        print(f"Tokens:  {total_tokens:,}")
        print(f"Cost:    ${total_cost:.6f}")
        return False, session, state

    if command == "/memory":
        memory = getattr(session, "memory", None)
        if memory is None:
            print("Memory is not enabled for this session.")
            return False, session, state
        sub = args[0].lower() if args else "list"
        if sub == "list":
            crystals = memory.list_crystals()
            if not crystals:
                print("No crystals stored. Add one with: /memory add <scope> <rule...>")
                return False, session, state
            print(f"{len(crystals)} crystal(s):")
            for c in crystals:
                scope_value = getattr(getattr(c, "scope", None), "value", "?")
                conf = getattr(c, "confidence", 0.0)
                print(f"  [{scope_value:<11}] (conf={conf:.2f}) {c.rule}")
            return False, session, state
        if sub == "add":
            if len(args) < 3:
                scopes = ", ".join(s.value for s in __import__('axon.memory.models', fromlist=['CrystalScope']).CrystalScope)
                print(f"Usage: /memory add <scope> <rule...>   scope ∈ {{{scopes}}}")
                return False, session, state
            scope_raw = args[1].lower()
            rule = " ".join(args[2:]).strip()
            try:
                from axon.memory.models import CrystalScope as _Scope
                scope_enum = _Scope(scope_raw)
            except (ValueError, KeyError):
                print(f"Unknown scope '{scope_raw}'.")
                return False, session, state
            crystal = memory.add_crystal(rule=rule, scope=scope_enum)
            print(f"Added crystal {crystal.id[:12]}… in scope {scope_enum.value}.")
            return False, session, state
        if sub == "recall":
            query = " ".join(args[1:]) or "(empty)"
            selection = memory.select_for_task(query)
            if not selection.crystals:
                print(f"No crystals matched '{query}'.")
                return False, session, state
            print(f"{len(selection.crystals)} relevant crystal(s) for: {query}")
            for c in selection.crystals:
                print(f"  - [{c.scope.value}] {c.rule}")
            return False, session, state
        print("Usage: /memory <list|add <scope> <rule>|recall <query>>")
        return False, session, state

    if command == "/learn":
        print(session.learning_stats())
        return False, session, state

    if command == "/tiers":
        print(session.tier_stats())
        return False, session, state

    if command == "/budget":
        if not args:
            print(f"Current budget: {session.config.model_budget.value}")
            print("Usage: /budget <economy|balanced|performance>")
            return False, session, state
        try:
            new_budget = ModelBudget(args[0].lower())
        except ValueError:
            print(f"Unknown budget: {args[0]}. Choose: economy, balanced, performance")
            return False, session, state
        session.config.model_budget = new_budget
        session.tiered_router.budget = new_budget
        print(f"Budget set to: {new_budget.value}")
        return False, session, state

    if command == "/critic":
        if not args:
            state_str = "on" if session.config.enable_critic else "off"
            print(f"Critic is currently {state_str}. Usage: /critic <on|off>")
            return False, session, state
        if args[0].lower() in ("on", "true", "1", "yes"):
            session.config.enable_critic = True
            print("Critic enabled — adversarial review will run after each agent pass.")
        else:
            session.config.enable_critic = False
            print("Critic disabled.")
        return False, session, state

    if command == "/audit":
        audit = getattr(session, "audit_log", None)
        if audit is None:
            print("No audit log attached to this session.")
            return False, session, state
        limit = int(args[0]) if args and args[0].isdigit() else 20
        events = audit.get_events()
        if not events:
            print("No audit events recorded yet.")
            print(f"(log path: {audit.path})")
            return False, session, state
        recent = events[-limit:]
        print(f"Last {len(recent)} of {len(events)} audit events  ({audit.path})")
        for ev in recent:
            ts = getattr(ev, "timestamp", "")
            agent = getattr(ev, "agent", "")
            action = getattr(ev, "action", "")
            outcome = getattr(ev, "outcome", "")
            tokens = getattr(ev, "tokens_used", 0)
            cost = getattr(ev, "cost_usd", 0.0)
            print(f"  {ts}  {agent:<22} {action:<14} {outcome:<8} tok={tokens:>6}  ${cost:.6f}")
        return False, session, state

    print(f"Unknown command: {command}. Use /help.")
    return False, session, state


def _build_state_from_args(args: argparse.Namespace) -> SessionState:
    accuracy_raw = getattr(args, "accuracy", "fast") or "fast"
    try:
        accuracy = AccuracyLevel(str(accuracy_raw).lower())
    except ValueError:
        accuracy = AccuracyLevel.FAST
    budget_raw = getattr(args, "budget", "balanced") or "balanced"
    try:
        budget = ModelBudget(str(budget_raw).lower())
    except ValueError:
        budget = ModelBudget.BALANCED
    return SessionState(
        workspace=_resolve_workspace(args.workspace),
        provider=ProviderProfile(args.provider),
        model=args.model,
        mode=SessionMode(args.mode),
        execution_mode=ExecutionMode(args.execution_mode),
        allow_web=bool(args.allow_web),
        accuracy_level=accuracy,
        model_budget=budget,
        enable_critic=not bool(getattr(args, "no_critic", False)),
    )


def _build_state_from_session(session: AxonSession) -> SessionState:
    return SessionState(
        workspace=str(session.config.workspace),
        provider=session.config.provider,
        model=session.model.model,
        mode=session.config.mode,
        execution_mode=session.config.execution_mode,
        allow_web=session.config.allow_web,
        accuracy_level=session.config.accuracy_level,
        model_budget=session.config.model_budget,
        enable_critic=session.config.enable_critic,
    )


def _maybe_run_wizard() -> None:
    manager = ConfigManager()
    if needs_first_time_setup(manager):
        try:
            run_first_time_setup(manager)
        except Exception as exc:  # noqa: BLE001
            print(format_error(exc, debug=_DEBUG))


def _build_or_resume_session(args: argparse.Namespace) -> AxonSession:
    _maybe_run_wizard()
    if getattr(args, "resume", None):
        workspace = _resolve_workspace(getattr(args, "workspace", None)) if getattr(args, "workspace", None) else None
        session = _resume_session(args.resume, workspace)
        if session is None:
            raise SystemExit(f"Could not resume session: {args.resume}")
        return session

    if getattr(args, "command", "") == "resume":
        workspace = _resolve_workspace(getattr(args, "workspace", None)) if getattr(args, "workspace", None) else None
        session = _resume_session(args.session_id, workspace)
        if session is None:
            raise SystemExit(f"Could not resume session: {args.session_id}")
        return session

    return _build_session(_build_state_from_args(args))


def _resume_session(session_id: str, workspace: str | None = None) -> AxonSession | None:
    if session_id == "latest":
        return AxonSession.resume_latest(workspace)
    return AxonSession.resume(session_id)


def _build_session(state: SessionState) -> AxonSession:
    config = WorkspaceSessionConfig(
        workspace_path=state.workspace,
        provider=state.provider,
        model=state.model or "",
        mode=state.mode,
        execution_mode=state.execution_mode,
        allow_web=state.allow_web,
        accuracy_level=state.accuracy_level,
        model_budget=state.model_budget,
        enable_critic=state.enable_critic,
    )
    return AxonSession(config)


def _resolve_workspace(path: str | None) -> str:
    if path:
        resolved = Path(path).expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise SystemExit(f"Workspace does not exist: {resolved}")
        return str(resolved)

    manager = ConfigManager()
    config = manager.load()

    # Filter to only existing directories
    recent = [
        p for p in config.recent_workspaces
        if Path(p).expanduser().resolve().exists()
        and Path(p).expanduser().resolve().is_dir()
    ]

    if recent:
        # Show picker
        _C   = "\033[36m"   # cyan
        _DIM = "\033[2m"
        _BO  = "\033[1m"
        _RS  = "\033[0m"
        print(f"\n  {_BO}Select workspace{_RS}\n")
        for i, ws in enumerate(recent, 1):
            marker = f"{_C}❯{_RS}" if i == 1 else " "
            print(f"  {marker} {_C}{i}{_RS}  {ws}")
        print(f"\n  {_DIM}Enter a number, or paste a new path. Press Enter for [1].{_RS}\n")
        try:
            entered = input("  workspace › ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("")
        if not entered:
            return str(Path(recent[0]).expanduser().resolve())
        if entered.isdigit():
            idx = int(entered) - 1
            if 0 <= idx < len(recent):
                return str(Path(recent[idx]).expanduser().resolve())
            raise SystemExit(f"Invalid selection: {entered}")
        # Treat as a new path
        resolved = Path(entered).expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise SystemExit(f"Workspace does not exist: {resolved}")
        return str(resolved)

    # No history — prompt for a path
    try:
        entered = input("  Workspace path: ").strip()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("")
    if not entered:
        raise SystemExit("A workspace path is required.")
    resolved = Path(entered).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise SystemExit(f"Workspace does not exist: {resolved}")
    return str(resolved)


def _models(args: argparse.Namespace) -> None:
    session = _build_session(_build_state_from_args(args))
    try:
        print(format_file_list(session.list_available_models()))
    finally:
        session.close()


def _providers() -> None:
    print(format_file_list([item.value for item in ProviderProfile]))


def _config() -> None:
    manager = ConfigManager()
    config = manager.load()
    print(f"Config path: {manager.path}")
    print(json.dumps(config.model_dump(mode="json"), indent=2))


def _print_summary(summary: Any) -> None:
    print()
    print(format_summary(summary))
    print()


if __name__ == "__main__":
    main()
