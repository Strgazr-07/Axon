from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from axon.workspace.repository import RepoMapBuilder


class WorkspaceRepositoryTests(unittest.TestCase):
    def test_repo_map_excludes_benchmarks_and_finds_entrypoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
            (root / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
            (root / "feature.py").write_text("class Widget:\n    pass\n", encoding="utf-8")
            (root / "benchmarks").mkdir()
            (root / "benchmarks" / "noise.py").write_text("def nope():\n    pass\n", encoding="utf-8")

            builder = RepoMapBuilder(str(root))
            repo_map = builder.build()

            indexed_paths = [item.path for item in repo_map.files]
            self.assertNotIn("benchmarks/noise.py", indexed_paths)
            self.assertIn("app.py", indexed_paths)
            self.assertIn("pyproject.toml", repo_map.manifests)
            self.assertIn("app.py", repo_map.entrypoints)
            self.assertIn("Widget", repo_map.symbol_index)

    def test_repo_map_retrieval_prefers_matching_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "service.py").write_text(
                "def authenticate_user(name: str) -> bool:\n    return True\n",
                encoding="utf-8",
            )
            (root / "helpers.py").write_text(
                "def slugify(value: str) -> str:\n    return value\n",
                encoding="utf-8",
            )
            builder = RepoMapBuilder(str(root))
            repo_map = builder.build()

            context = builder.retrieve(repo_map, "Where is authenticate_user defined?", max_files=2)
            self.assertTrue(context.files)
            self.assertEqual(context.files[0].path, "service.py")

    def test_repo_map_builds_reverse_import_graph_and_test_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "service.py").write_text("def authenticate_user(name: str) -> bool:\n    return True\n", encoding="utf-8")
            (root / "api.py").write_text("from service import authenticate_user\n", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "test_service.py").write_text(
                "from service import authenticate_user\n\ndef test_authenticate_user():\n    assert authenticate_user('a') is True\n",
                encoding="utf-8",
            )

            builder = RepoMapBuilder(str(root))
            repo_map = builder.build()

            self.assertIn("api.py", repo_map.reverse_import_graph.get("service.py", []))
            self.assertIn("tests/test_service.py", repo_map.test_mapping.get("service.py", []))


if __name__ == "__main__":
    unittest.main()
