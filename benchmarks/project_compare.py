"""
Project benchmark: compare raw vs axon(STANDARD) on a multi-file CLI project.

This script:
1) Prompts the model to generate a full project using a strict file-block format.
2) Writes files to isolated output folders.
3) Injects a fixed unittest suite and runs it.
4) Reports pass rate, cost, tokens, and wall time for raw vs mesh.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from axon.llm.router import ModelClient
from axon.mesh import axon


MODEL = "ollama/qwen2.5:1.5b"
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "benchmarks" / "project_runs"
AUDIT_DIR = REPO_ROOT / "benchmarks" / ".audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


PROJECT_PROMPT = """You are building a Python 3.11 project from scratch.
Project name: PulseBoard (personal kanban CLI)

Requirements:
- Use only the Python standard library.
- Create a package named `pulseboard` with these modules. All files must be under
  the `pulseboard/` directory, for example `pulseboard/models.py`:
  - `models.py`: define a dataclass `Task` with fields:
      id: int
      title: str
      status: str  (must be one of "todo", "doing", "done")
      tags: list[str]
      created_at: str  (ISO date string, e.g. "2026-03-16")
      due: str | None
      priority: int  (1-5)
    Provide methods:
      - to_dict(self) -> dict
      - @classmethod from_dict(cls, data: dict) -> Task
  - `storage.py`: implement
      - load_tasks(path: str) -> list[Task]
        * if file does not exist, return []
      - save_tasks(path: str, tasks: list[Task]) -> None
        * create parent directories if needed
        * save as JSON list of dicts
  - `service.py`: implement
      - add_task(tasks: list[Task], title: str, tags: list[str] | None = None,
                 due: str | None = None, priority: int = 3) -> Task
        * assigns id = 1 + max existing id (or 1 if none)
        * status defaults to "todo"
        * created_at uses date.today().isoformat()
      - complete_task(tasks: list[Task], task_id: int) -> bool
        * sets status to "done" and returns True if found else False
      - move_task(tasks: list[Task], task_id: int, status: str) -> bool
        * status must be one of "todo","doing","done"; invalid -> raise ValueError
        * returns True if found else False
      - filter_tasks(tasks: list[Task], status: str | None = None,
                     tag: str | None = None) -> list[Task]
      - stats(tasks: list[Task]) -> dict with:
          {"total": int, "by_status": {"todo": int, "doing": int, "done": int}}
  - `cli.py`: implement a CLI with argparse. Commands:
      add TITLE [--tag TAG]* [--due DATE] [--priority N] [--file PATH]
      list [--status STATUS] [--tag TAG] [--file PATH]
      done ID [--file PATH]
      move ID STATUS [--file PATH]
      stats [--file PATH]
    * default storage path: env PULSEBOARD_PATH or ".pulseboard.json" in cwd
    * outputs:
        add:   "added <id>"
        list:  one task per line: "id status priority title [tag1,tag2]"
        done:  "done <id>" or "not-found <id>"
        move:  "moved <id> <status>" or "not-found <id>"
        stats: JSON string of stats dict
    * expose main(argv=None) -> int
  - `__main__.py`: run cli.main()
- Add package __init__.py exporting Task and key service functions.

Output format (STRICT):
For each file, emit:
# FILE: relative/path
<file content>
# END FILE

Rules:
- Every file MUST end with its own `# END FILE`.
- Do NOT use markdown or code fences.
- Do not include any text outside file blocks.
"""


TEST_SUITE = """import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

from pulseboard.models import Task
from pulseboard.storage import load_tasks, save_tasks
from pulseboard.service import (
    add_task,
    complete_task,
    filter_tasks,
    move_task,
    stats,
)


class PulseBoardTests(unittest.TestCase):
    def test_task_roundtrip(self):
        task = Task(
            id=1,
            title="Test",
            status="todo",
            tags=["a", "b"],
            created_at="2026-03-16",
            due=None,
            priority=3,
        )
        data = task.to_dict()
        rebuilt = Task.from_dict(data)
        self.assertEqual(task, rebuilt)

    def test_load_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.json"
            tasks = load_tasks(str(path))
            self.assertEqual(tasks, [])

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "board.json"
            tasks = [
                Task(
                    id=1,
                    title="Alpha",
                    status="todo",
                    tags=["x", "y"],
                    created_at="2026-03-16",
                    due="2026-04-01",
                    priority=2,
                )
            ]
            save_tasks(str(path), tasks)
            loaded = load_tasks(str(path))
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].title, "Alpha")
            self.assertEqual(loaded[0].tags, ["x", "y"])
            self.assertEqual(loaded[0].status, "todo")

    def test_add_and_complete(self):
        tasks = []
        t1 = add_task(tasks, "A")
        t2 = add_task(tasks, "B", tags=["k"], priority=2)
        self.assertEqual(t1.id, 1)
        self.assertEqual(t2.id, 2)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(t2.tags, ["k"])
        self.assertEqual(t1.status, "todo")
        self.assertTrue(date.fromisoformat(t1.created_at))
        self.assertTrue(complete_task(tasks, 1))
        self.assertEqual(tasks[0].status, "done")
        self.assertFalse(complete_task(tasks, 99))

    def test_move_and_filter(self):
        tasks = [
            Task(id=1, title="A", status="todo", tags=["x"], created_at="2026-03-16", due=None, priority=3),
            Task(id=2, title="B", status="doing", tags=["y"], created_at="2026-03-16", due=None, priority=3),
            Task(id=3, title="C", status="done", tags=["x"], created_at="2026-03-16", due=None, priority=3),
        ]
        self.assertTrue(move_task(tasks, 1, "doing"))
        self.assertEqual(tasks[0].status, "doing")
        with self.assertRaises(ValueError):
            move_task(tasks, 1, "invalid")
        only_done = filter_tasks(tasks, status="done")
        self.assertEqual([t.id for t in only_done], [3])
        tagged_x = filter_tasks(tasks, tag="x")
        self.assertEqual([t.id for t in tagged_x], [1, 3])

    def test_stats(self):
        tasks = [
            Task(id=1, title="A", status="todo", tags=[], created_at="2026-03-16", due=None, priority=3),
            Task(id=2, title="B", status="doing", tags=[], created_at="2026-03-16", due=None, priority=3),
            Task(id=3, title="C", status="done", tags=[], created_at="2026-03-16", due=None, priority=3),
            Task(id=4, title="D", status="done", tags=[], created_at="2026-03-16", due=None, priority=3),
        ]
        summary = stats(tasks)
        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["by_status"]["todo"], 1)
        self.assertEqual(summary["by_status"]["doing"], 1)
        self.assertEqual(summary["by_status"]["done"], 2)

    def test_cli_add_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            board = Path(tmp) / "board.json"
            cmd = [
                sys.executable,
                "-m",
                "pulseboard",
                "add",
                "Task CLI",
                "--tag",
                "x",
                "--priority",
                "2",
                "--file",
                str(board),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("added", result.stdout.lower())

            cmd = [
                sys.executable,
                "-m",
                "pulseboard",
                "list",
                "--file",
                str(board),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("Task CLI", result.stdout)


if __name__ == "__main__":
    unittest.main()
"""


RUNNER_SCRIPT = """import io
import json
import sys
import unittest

loader = unittest.TestLoader()
suite = loader.discover("tests")
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
summary = {
    "tests_run": result.testsRun,
    "failures": len(result.failures),
    "errors": len(result.errors),
    "skipped": len(result.skipped),
    "was_successful": result.wasSuccessful(),
    "output": stream.getvalue(),
}
print(json.dumps(summary))
sys.exit(0 if result.wasSuccessful() else 1)
"""


FILE_HEADER_RE = re.compile(r"^# FILE:\s*(.+?)\s*$", re.MULTILINE)


@dataclass
class RunMetrics:
    config: str
    status: str
    error: str
    tokens: int
    cost_usd: float
    wall_time_ms: float
    tests_run: int
    tests_failed: int
    tests_errors: int
    pass_rate: float
    output_dir: str
    raw_output_path: str
    extra_text: bool


@contextmanager
def _temp_cwd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _strip_code_fences(content: str) -> str:
    if "```" not in content:
        return content
    lines = content.splitlines()
    cleaned: list[str] = []
    for line in lines:
        if line.strip().startswith("```"):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def _parse_files(raw: str) -> tuple[list[tuple[str, str]], bool]:
    matches = list(FILE_HEADER_RE.finditer(raw))
    if not matches:
        return [], bool(raw.strip())

    files: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        rel_path = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        chunk = raw[start:end]
        chunk = re.sub(r"(?m)^\s*# END FILE\s*$", "", chunk).strip("\n")
        chunk = _strip_code_fences(chunk).rstrip()
        files.append((rel_path, chunk))

    extra_text = bool(raw[: matches[0].start()].strip())
    trailing = raw[matches[-1].end() :].strip()
    extra_text = extra_text or bool(trailing)
    return files, extra_text


def _safe_join(root: Path, rel_path: str) -> Path | None:
    if not rel_path or rel_path.startswith(("/", "\\", "~")):
        return None
    if ".." in Path(rel_path).parts:
        return None
    return root / rel_path


def _write_files(root: Path, files: list[tuple[str, str]]) -> None:
    for rel_path, content in files:
        target = _safe_join(root, rel_path)
        if target is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content.rstrip() + "\n", encoding="utf-8")


def _inject_tests(root: Path) -> None:
    tests_dir = root / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "test_pulseboard.py").write_text(TEST_SUITE, encoding="utf-8")
    (root / "run_tests.py").write_text(RUNNER_SCRIPT, encoding="utf-8")


async def _generate_raw(prompt: str) -> tuple[str, int, float, float, str]:
    client = ModelClient(model=MODEL)
    started = time.perf_counter()
    result = await client.call(
        prompt=prompt,
        system="You are a senior software engineer. Return only the requested file blocks.",
        temperature=0.0,
        max_tokens=2600,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    cost_basis = getattr(result, "cost_basis", "estimated_local_rate_card")
    return result.content, result.total_tokens, result.cost_usd, elapsed_ms, cost_basis


async def _generate_mesh(prompt: str) -> tuple[str, int, float, float, str]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with _temp_cwd(OUTPUT_ROOT):
        mesh = axon(
            model=MODEL,
            accuracy="standard",
            audit_log_path=str((AUDIT_DIR / "project_mesh_standard.jsonl").resolve()),
        )
        started = time.perf_counter()
        result = await mesh.run(prompt)
        elapsed_ms = result.wall_time_ms or ((time.perf_counter() - started) * 1000)
        cost_basis = getattr(result, "cost_basis", "estimated_local_rate_card")
        return result.output, result.total_tokens, result.total_cost_usd, elapsed_ms, cost_basis


def _run_tests(project_root: Path) -> tuple[int, int, int, bool, str]:
    try:
        result = subprocess.run(
            [sys.executable, "run_tests.py"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return 0, 0, 1, False, "Test timeout exceeded."

    output = result.stdout.strip()
    try:
        summary = json.loads(output)
        tests_run = int(summary.get("tests_run", 0))
        failures = int(summary.get("failures", 0))
        errors = int(summary.get("errors", 0))
        success = bool(summary.get("was_successful", False))
        detail = summary.get("output", "")
        return tests_run, failures, errors, success, detail
    except Exception:
        detail = (output or "") + "\n" + (result.stderr or "")
        return 0, 0, 1, False, detail


async def _run_config(kind: str) -> RunMetrics:
    timestamp = int(time.time())
    out_dir = OUTPUT_ROOT / f"{timestamp}_{kind}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if kind == "raw":
        content, tokens, cost, wall_ms, _cost_basis = await _generate_raw(PROJECT_PROMPT)
        config_label = f"raw/{MODEL}"
    else:
        content, tokens, cost, wall_ms, _cost_basis = await _generate_mesh(PROJECT_PROMPT)
        config_label = f"mesh/{MODEL}/STANDARD"

    raw_output_path = out_dir / "model_output.txt"
    raw_output_path.write_text(content, encoding="utf-8")

    files, extra_text = _parse_files(content)
    if not files:
        return RunMetrics(
            config=config_label,
            status="error",
            error="No files parsed from output.",
            tokens=tokens,
            cost_usd=cost,
            wall_time_ms=wall_ms,
            tests_run=0,
            tests_failed=0,
            tests_errors=1,
            pass_rate=0.0,
            output_dir=str(out_dir),
            raw_output_path=str(raw_output_path),
            extra_text=extra_text,
        )

    _write_files(out_dir, files)
    _inject_tests(out_dir)

    tests_run, failures, errors, success, detail = _run_tests(out_dir)
    error_msg = "" if success else detail[:2000]
    pass_rate = 0.0
    total_issues = failures + errors
    if tests_run > 0:
        pass_rate = max(0.0, (tests_run - total_issues) / tests_run)

    return RunMetrics(
        config=config_label,
        status="ok" if success else "failed",
        error=error_msg,
        tokens=tokens,
        cost_usd=cost,
        wall_time_ms=wall_ms,
        tests_run=tests_run,
        tests_failed=failures,
        tests_errors=errors,
        pass_rate=pass_rate,
        output_dir=str(out_dir),
        raw_output_path=str(raw_output_path),
        extra_text=extra_text,
    )


async def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("PROJECT BENCHMARK: PulseBoard (raw vs mesh/standard)")
    print("=" * 72)
    print(f"Model: {MODEL}")
    print()

    raw_metrics = await _run_config("raw")
    mesh_metrics = await _run_config("mesh")

    report = {
        "project": "PulseBoard",
        "model": MODEL,
        "raw": asdict(raw_metrics),
        "mesh_standard": asdict(mesh_metrics),
    }

    out_path = OUTPUT_ROOT / f"project_report_{int(time.time())}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _render(m: RunMetrics) -> str:
        return (
            f"{m.config}\n"
            f"  status={m.status} pass_rate={m.pass_rate:.2%} "
            f"tests={m.tests_run} failures={m.tests_failed} errors={m.tests_errors}\n"
            f"  tokens={m.tokens} cost=${m.cost_usd:.6f} time_ms={m.wall_time_ms:.0f}\n"
            f"  extra_text={m.extra_text} output_dir={m.output_dir}\n"
        )

    print(_render(raw_metrics))
    print(_render(mesh_metrics))
    print(f"Report saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
