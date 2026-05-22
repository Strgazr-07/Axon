from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from axon.workspace.hunks import (
    filter_diff_by_path,
    parse_hunk_selector,
    parse_unified_diff,
    revert_hunks_in_working_file,
)


_THREE_HUNK_DIFF = """\
--- a/numbers.py
+++ b/numbers.py
@@ -1,3 +1,3 @@
-line1
+LINE1
 line2
 line3
@@ -5,3 +5,3 @@
 line5
-line6
+LINE6
 line7
@@ -10,3 +10,3 @@
 line10
 line11
-line12
+LINE12
"""


class HunkParserTests(unittest.TestCase):
    def test_parse_three_hunks(self) -> None:
        files = parse_unified_diff(_THREE_HUNK_DIFF)
        self.assertEqual(len(files), 1)
        f = files[0]
        self.assertEqual(f.path, "numbers.py")
        self.assertEqual(len(f.hunks), 3)
        self.assertEqual([h.index for h in f.hunks], [1, 2, 3])

    def test_filter_by_path(self) -> None:
        scoped = filter_diff_by_path(_THREE_HUNK_DIFF, "numbers.py")
        self.assertIn("@@", scoped)
        self.assertIn("numbers.py", scoped)
        self.assertEqual(filter_diff_by_path(_THREE_HUNK_DIFF, "missing.py"), "")

    def test_selector_parsing(self) -> None:
        self.assertEqual(parse_hunk_selector("foo.py"), ("foo.py", None))
        self.assertEqual(parse_hunk_selector("foo.py:1,3"), ("foo.py", [1, 3]))
        self.assertEqual(parse_hunk_selector("foo.py:1-3"), ("foo.py", [1, 2, 3]))
        self.assertEqual(parse_hunk_selector("foo.py:2,1,1"), ("foo.py", [1, 2]))

    def test_revert_keeps_selected_hunks(self) -> None:
        # Create a working file that reflects ALL hunks applied (post-state).
        post_state = (
            "LINE1\nline2\nline3\nline4\nline5\nLINE6\nline7\nline8\nline9\n"
            "line10\nline11\nLINE12\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "numbers.py"
            target.write_text(post_state, encoding="utf-8")
            files = parse_unified_diff(_THREE_HUNK_DIFF)
            file_diff = files[0]
            # Keep hunks 1 and 3, revert hunk 2.
            ok = revert_hunks_in_working_file(target, file_diff, [2])
            self.assertTrue(ok)

            result = target.read_text(encoding="utf-8")
            # Hunk 1 + 3 still applied; hunk 2 reverted.
            self.assertIn("LINE1", result)
            self.assertIn("LINE12", result)
            self.assertIn("line6\n", result)  # reverted from LINE6
            self.assertNotIn("LINE6", result)


if __name__ == "__main__":
    unittest.main()
