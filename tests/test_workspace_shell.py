from __future__ import annotations

import unittest

from axon.workspace.models import AgentRunSummary, ApprovalState, SessionMode
from axon.workspace.shell import format_summary, parse_command, read_repl_input


class WorkspaceShellTests(unittest.TestCase):
    def test_parse_command_supports_quoted_paths(self) -> None:
        parsed = parse_command('/show "folder with spaces/app.py"')
        self.assertEqual(parsed.name, "/show")
        self.assertEqual(parsed.args, ["folder with spaces/app.py"])

    def test_read_repl_input_supports_line_continuations(self) -> None:
        inputs = iter(["first line \\", "second line"])
        raw = read_repl_input(lambda _: next(inputs))
        self.assertEqual(raw, "first line\nsecond line")

    def test_format_summary_mentions_pending_changes(self) -> None:
        summary = AgentRunSummary(
            session_id="session-1",
            mode=SessionMode.AGENT,
            output="Done.",
            changed_files=["app.py"],
            requires_apply=True,
            approval_state=ApprovalState.PENDING,
        )
        rendered = format_summary(summary)
        self.assertIn("app.py", rendered)
        self.assertIn("/apply", rendered)


if __name__ == "__main__":
    unittest.main()
