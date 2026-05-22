# Axon

**The AI coding agent that runs a committee, not a solo performer.**

Most AI coding tools send your task to one model and hope it gets it right. Axon runs an internal committee: a Researcher that reads your codebase, a Planner that designs the approach, a Coder that implements it, and a Critic that specifically tries to break the result before you ever see the diff. Each agent can run on a different model — cheap and fast where it doesn't matter, capable and thorough where it does.

It works with local Ollama models or any hosted provider. Nothing is applied to your files without your approval.

---

## What makes Axon different

### 1. Adversarial critic built into every agent run

After the Coder produces a change, Axon runs a separate **Critic agent** with a deliberately hostile posture — its job is to find what's wrong. It looks for logic errors, security vulnerabilities, missing edge cases, and API contract violations. If it finds blockers, it triggers a targeted repair pass before you see the diff. This is not the Coder reviewing its own work — it is a separate agent with a separate model and a separate mandate.

You can see the verdict in every summary:

```
Critic: ✓ APPROVE (confidence 87%)
  No significant issues found.

Critic: △ REVISE (confidence 91%)
  [concern] auth/login.py: Missing rate-limit check on failed attempts
    Fix: Add a per-IP counter before the password comparison block.
  [nitpick] auth/login.py: Variable name 'u' is ambiguous
    Fix: Rename to 'user' for clarity.
```

### 2. Cost-optimal model routing

Axon automatically uses the right model tier for each operation. File retrieval and context scanning use a cheap, fast model. Planning and editing use your chosen model. Adversarial critique uses the most capable model available — because catching a bug before it ships is worth the extra tokens.

You set the budget. Axon allocates:

```bash
axon chat --workspace ./my-project --budget balanced    # default: smart routing
axon chat --workspace ./my-project --budget economy     # cheapest for everything
axon chat --workspace ./my-project --budget performance # best for everything
```

Switch mid-session:

```text
/budget economy
/budget balanced
/budget performance
/tiers    # see token usage by tier
```

### 3. Gets smarter the more you use it

Every successful agent run automatically extracts project-specific patterns and stores them as memory crystals. Co-change patterns (these files tend to change together), validation patterns (these checks matter for this kind of task), and workflow patterns are all learned and injected into future runs.

After 20 sessions, Axon knows things about your codebase that no fresh-start tool ever will:

```text
/learn

Memory: 34 pattern(s) learned
  22 project-specific, 12 global
  8 high-confidence (≥0.6) — actively injected into prompts
Recent patterns:
  [82%] Changes to auth/* often require editing tests/test_auth.py, config/roles.py
  [71%] After changes like 'add endpoint', run: pytest tests/api/, ruff check
  [61%] This project uses pytest fixtures not unittest setUp
```

---

## How it works

```
your prompt
  → Researcher gathers relevant files (cheap model)
  → Planner designs the change (your model)
  → Coder writes the edits (your model)
  → edits applied to isolated working tree
  → ripple analysis (downstream imports + related tests)
  → targeted validation (compile, lint, test, typecheck)
  → repair loop if validation fails
  → Critic adversarially reviews the diff (capable model)
  → critic-driven repair if blockers found
  → pending diff ready for your review
  → /diff /approve /apply or /reject
```

---

## Requirements

- Python 3.11+
- Git (recommended; required for `git_worktree` mode)
- [Ollama](https://ollama.com) (optional, for local models)

---

## Install

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[mcp]"     # Claude Code / Cursor MCP integration
pip install -e ".[server]"  # REST API server
pip install -e ".[all]"     # everything
```

---

## Quickstart

```bash
# Interactive session — auto-detects Ollama
axon chat --workspace ./my-project

# With explicit model
axon chat --workspace ./my-project --provider anthropic --model claude-opus-4-7

# One-shot
axon run --workspace ./my-project --mode agent "Add rate limiting to /login"

# With budget control
axon chat --workspace ./my-project --budget economy
```

---

## Supported providers

| Provider | Environment variable |
|---|---|
| `ollama` | None (auto-detected) |
| `openai` | `OPENAI_API_KEY` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `groq` | `GROQ_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |

---

## Modes

| Mode | What it does |
|---|---|
| `ask` | Answers questions grounded in your repo. No files changed. |
| `plan` | Produces a written change plan. No files changed. |
| `agent` | Full committee loop: plan → code → validate → critic → diff. |

```bash
axon run --workspace . --mode ask "Where is auth defined?"
axon run --workspace . --mode plan "Refactor login to use JWT"
axon run --workspace . --mode agent "Add request logging to all endpoints"
```

---

## Accuracy levels

| Level | Behavior |
|---|---|
| `fast` | Default. Standard LLM editing pass. |
| `standard` | Adds a workspace edit verification pass. |
| `thorough` | Full multi-layer accuracy engine. |

---

## Execution isolation

| Mode | Behavior |
|---|---|
| `git_worktree` | Edits in a separate git worktree. Safest default. |
| `sandbox_copy` | Edits in a temporary copy. |
| `live_workspace` | Edits directly in your directory. |

---

## Slash commands

| Command | Behavior |
|---|---|
| `/help` | Show all commands |
| `/mode <ask\|plan\|agent>` | Switch mode |
| `/model <model>` | Switch model |
| `/accuracy <fast\|standard\|thorough>` | Change verification depth |
| `/budget <economy\|balanced\|performance>` | Change model cost routing |
| `/critic <on\|off>` | Toggle adversarial critic |
| `/diff [path]` | Show pending diff |
| `/approve` | Mark change set approved |
| `/apply` | Apply the full change set |
| `/apply <path>:1,3` | Apply selected hunks |
| `/reject` | Discard changes |
| `/learn` | Show what Axon has learned about this codebase |
| `/tiers` | Show model tier usage and token costs |
| `/cost` | Show total token usage and cost |
| `/memory list` | List learned memory rules |
| `/audit [N]` | Show recent agent actions |
| `/status` | Show full session status |
| `/history [N]` | Show recent conversation turns |
| `/files [query]` | List relevant files |
| `/show <path>` | Print a file from the working tree |
| `/checks` | Show last validation results |
| `/resume [id\|latest]` | Resume a saved session |
| `/exit` | Leave the session |

---

## MCP server (Claude Code / Cursor)

```bash
pip install -e ".[mcp]"
axon mcp --workspace ./my-project
```

Claude Code config (`~/.claude/mcp_servers.json`):

```json
{
  "mcpServers": {
    "axon": {
      "command": "axon",
      "args": ["mcp"]
    }
  }
}
```

MCP tools: `set_workspace`, `ask`, `plan`, `agent`, `diff`, `safety_review`, `approve`, `apply`, `reject`, `status`, `memory_list`, `memory_add`

---

## CLI reference

```bash
axon chat --workspace <path> [--provider <p>] [--model <m>] [--accuracy <a>] [--budget <b>] [--no-critic]
axon run  --workspace <path> --mode <ask|plan|agent> "<prompt>"
axon resume <latest|session-id>
axon models --provider <p>
axon providers
axon config
axon mcp [--workspace <path>]
axon serve
axon --version
```

---

## Session storage

| Platform | Location |
|---|---|
| Windows | `%APPDATA%\axon\` |
| Linux / macOS | `~/.config/axon/` |

---

## Debug mode

```bash
AXON_DEBUG=1 axon chat --workspace ./my-project
```

---

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/
# 32 tests passing
```

---
## Note

This is a experimental Project that i started working and rightnow out of ideas, so if anyone has any ideas or to Know more about Axon mail to Alphadj29@gmail.com

## License

MIT
