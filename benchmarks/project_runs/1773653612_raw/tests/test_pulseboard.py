import subprocess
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
