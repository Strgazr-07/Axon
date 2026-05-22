"""Workspace repo mapping and retrieval."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from axon.workspace.config import app_data_dir
from axon.workspace.models import RetrievedContext, RetrievedFile

DEFAULT_IGNORE_PATTERNS = [
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "benchmarks",
    "project_runs",
    "*.pyc",
    "*.pyo",
    "*.so",
    "*.dll",
    "*.exe",
    "*.bin",
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.gif",
    "*.pdf",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.log",
    "*output*.txt",
]

MANIFEST_NAMES = {
    "pyproject.toml",
    "package.json",
    "requirements.txt",
    "poetry.lock",
    "Cargo.toml",
    "go.mod",
    "tsconfig.json",
    "Dockerfile",
    "docker-compose.yml",
}

ENTRYPOINT_NAMES = {
    "main.py",
    "app.py",
    "server.py",
    "__main__.py",
    "manage.py",
    "index.ts",
    "index.js",
}

LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".cs": "csharp",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
}


@dataclass
class RepoFile:
    path: str
    language: str
    size: int
    symbols: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    hash: str = ""


@dataclass
class RepoMap:
    workspace_path: str
    files: list[RepoFile] = field(default_factory=list)
    manifests: list[str] = field(default_factory=list)
    entrypoints: list[str] = field(default_factory=list)
    languages: dict[str, int] = field(default_factory=dict)
    symbol_index: dict[str, list[str]] = field(default_factory=dict)
    import_graph: dict[str, list[str]] = field(default_factory=dict)
    reverse_import_graph: dict[str, list[str]] = field(default_factory=dict)
    test_mapping: dict[str, list[str]] = field(default_factory=dict)
    fingerprint: str = ""

    def summary(self) -> str:
        top_languages = ", ".join(
            f"{name}:{count}" for name, count in sorted(
                self.languages.items(),
                key=lambda item: (-item[1], item[0]),
            )[:5]
        )
        manifests = ", ".join(self.manifests[:5]) or "none"
        entrypoints = ", ".join(self.entrypoints[:5]) or "none"
        return (
            f"Workspace: {self.workspace_path}\n"
            f"Files indexed: {len(self.files)}\n"
            f"Languages: {top_languages or 'unknown'}\n"
            f"Manifests: {manifests}\n"
            f"Entrypoints: {entrypoints}"
        )

    def to_dict(self) -> dict:
        return {
            "workspace_path": self.workspace_path,
            "files": [
                {
                    "path": item.path,
                    "language": item.language,
                    "size": item.size,
                    "symbols": item.symbols,
                    "imports": item.imports,
                    "hash": item.hash,
                }
                for item in self.files
            ],
            "manifests": self.manifests,
            "entrypoints": self.entrypoints,
            "languages": self.languages,
            "symbol_index": self.symbol_index,
            "import_graph": self.import_graph,
            "reverse_import_graph": self.reverse_import_graph,
            "test_mapping": self.test_mapping,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RepoMap":
        return cls(
            workspace_path=data.get("workspace_path", ""),
            files=[
                RepoFile(
                    path=item.get("path", ""),
                    language=item.get("language", "text"),
                    size=item.get("size", 0),
                    symbols=list(item.get("symbols", [])),
                    imports=list(item.get("imports", [])),
                    hash=item.get("hash", ""),
                )
                for item in data.get("files", [])
            ],
            manifests=list(data.get("manifests", [])),
            entrypoints=list(data.get("entrypoints", [])),
            languages=dict(data.get("languages", {})),
            symbol_index={key: list(value) for key, value in data.get("symbol_index", {}).items()},
            import_graph={key: list(value) for key, value in data.get("import_graph", {}).items()},
            reverse_import_graph={key: list(value) for key, value in data.get("reverse_import_graph", {}).items()},
            test_mapping={key: list(value) for key, value in data.get("test_mapping", {}).items()},
            fingerprint=data.get("fingerprint", ""),
        )


class RepoMapBuilder:
    """Build and query a lightweight lexical repo map."""

    def __init__(
        self,
        workspace_path: str,
        ignore_patterns: list[str] | None = None,
        max_file_size: int = 250_000,
    ) -> None:
        self.workspace = Path(workspace_path).resolve()
        self.ignore_patterns = ignore_patterns or list(DEFAULT_IGNORE_PATTERNS)
        self.max_file_size = max_file_size
        self.cache_path = app_data_dir() / "indices" / f"{self._workspace_key()}.json"

    def build(self) -> RepoMap:
        cached = self._load_cached()
        fingerprint = self._compute_fingerprint()
        if cached is not None and cached.fingerprint == fingerprint:
            return cached

        files: list[RepoFile] = []
        languages = Counter()
        manifests: list[str] = []
        entrypoints: list[str] = []
        symbol_index: dict[str, list[str]] = defaultdict(list)
        import_graph: dict[str, list[str]] = {}

        for path in self.workspace.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(self.workspace).as_posix()
            if self._is_ignored(rel):
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size > self.max_file_size:
                continue
            if self._looks_binary(path):
                continue

            language = LANGUAGE_BY_SUFFIX.get(path.suffix.lower(), "text")
            symbols = self._extract_symbols(path)
            imports = self._extract_imports(path)
            repo_file = RepoFile(
                path=rel,
                language=language,
                size=size,
                symbols=symbols,
                imports=imports,
                hash=self._file_hash(path),
            )
            files.append(repo_file)
            languages[language] += 1
            import_graph[rel] = imports

            if path.name in MANIFEST_NAMES:
                manifests.append(rel)
            if path.name in ENTRYPOINT_NAMES:
                entrypoints.append(rel)
            for symbol in symbols:
                symbol_index[symbol].append(rel)

        reverse_import_graph = self._build_reverse_import_graph(files, import_graph)
        test_mapping = self._build_test_mapping(files)

        repo_map = RepoMap(
            workspace_path=str(self.workspace),
            files=sorted(files, key=lambda item: item.path),
            manifests=sorted(manifests),
            entrypoints=sorted(entrypoints),
            languages=dict(languages),
            symbol_index=dict(symbol_index),
            import_graph=import_graph,
            reverse_import_graph=reverse_import_graph,
            test_mapping=test_mapping,
            fingerprint=fingerprint,
        )
        self._save_cached(repo_map)
        return repo_map

    def refresh(self, repo_map: RepoMap, changed_files: list[str]) -> RepoMap:
        if not changed_files:
            return repo_map
        return self.build()

    def retrieve(
        self,
        repo_map: RepoMap,
        query: str,
        *,
        max_files: int = 6,
        max_chars_per_file: int = 6_000,
    ) -> RetrievedContext:
        terms = _tokenize(query)
        scored: list[tuple[float, RepoFile, str]] = []

        for repo_file in repo_map.files:
            path_score = sum(2 for term in terms if term in repo_file.path.lower())
            symbol_score = sum(3 for term in terms if term in [s.lower() for s in repo_file.symbols])
            import_score = sum(1 for term in terms if term in [s.lower() for s in repo_file.imports])
            heuristic = 0
            if repo_file.path in repo_map.manifests:
                heuristic += 2
            if repo_file.path in repo_map.entrypoints:
                heuristic += 1
            if repo_file.path.startswith("tests/") or "/tests/" in repo_file.path:
                heuristic += 1
            score = float(path_score + symbol_score + import_score + heuristic)

            preview_reason = []
            if path_score:
                preview_reason.append("path")
            if symbol_score:
                preview_reason.append("symbol")
            if import_score:
                preview_reason.append("import")
            if heuristic:
                preview_reason.append("repo-role")

            if score <= 0:
                content_score = self._content_match_score(self.workspace / repo_file.path, terms)
                score += content_score
                if content_score:
                    preview_reason.append("content")

            if score > 0:
                scored.append((score, repo_file, ", ".join(preview_reason) or "content"))

        scored.sort(key=lambda item: (-item[0], item[1].path))
        selected = scored[:max_files]
        omitted = max(0, len(scored) - len(selected))
        files: list[RetrievedFile] = []
        for score, repo_file, reason in selected:
            content, excerpt = self._read_excerpt(self.workspace / repo_file.path, max_chars_per_file)
            files.append(
                RetrievedFile(
                    path=repo_file.path,
                    score=score,
                    reason=reason,
                    excerpt=excerpt,
                    content=content,
                )
            )

        return RetrievedContext(
            query=query,
            files=files,
            repo_summary=repo_map.summary(),
            omitted_count=omitted,
        )

    def _is_ignored(self, rel_path: str) -> bool:
        parts = rel_path.split("/")
        for part in parts:
            if part.startswith(".") and part not in {".env", ".editorconfig"}:
                if part != ".":
                    return True
        for pattern in self.ignore_patterns:
            normalized = pattern.replace("\\", "/")
            if "/" not in normalized and normalized in parts:
                return True
            if fnmatch.fnmatch(rel_path, normalized):
                return True
            if rel_path.startswith(normalized.rstrip("/") + "/"):
                return True
        return False

    @staticmethod
    def _looks_binary(path: Path) -> bool:
        try:
            with open(path, "rb") as handle:
                chunk = handle.read(1024)
        except OSError:
            return True
        return b"\x00" in chunk

    @staticmethod
    def _extract_symbols(path: Path) -> list[str]:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            return []
        symbols = re.findall(r"^\s*(?:def|class|function|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.MULTILINE)
        imports = re.findall(r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_\.]*)", text, re.MULTILINE)
        combined = symbols + [item.split(".")[0] for item in imports]
        seen: list[str] = []
        for symbol in combined:
            if symbol not in seen:
                seen.append(symbol)
        return seen[:40]

    @staticmethod
    def _extract_imports(path: Path) -> list[str]:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            return []
        imports = re.findall(
            r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_\.]*)",
            text,
            re.MULTILINE,
        )
        js_imports = re.findall(
            r"""(?:from|require\() ['"]([^'"]+)['"]""",
            text,
        )
        combined = [item.split(".")[0] for item in imports] + [item.split("/", 1)[0] for item in js_imports]
        seen: list[str] = []
        for item in combined:
            if item and item not in seen:
                seen.append(item)
        return seen[:40]

    @staticmethod
    def _content_match_score(path: Path, terms: set[str]) -> float:
        if not terms:
            return 0.0
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            return 0.0
        lowered = text.lower()
        hits = sum(1 for term in terms if term in lowered)
        return float(hits)

    @staticmethod
    def _read_excerpt(path: Path, max_chars: int) -> tuple[str, str]:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            return "", ""
        content = text[:max_chars]
        excerpt = "\n".join(content.splitlines()[:80])
        return content, excerpt

    def _workspace_key(self) -> str:
        return hashlib.sha1(str(self.workspace).encode("utf-8")).hexdigest()[:16]

    def _compute_fingerprint(self) -> str:
        parts: list[str] = []
        for path in self.workspace.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(self.workspace).as_posix()
            if self._is_ignored(rel):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            parts.append(f"{rel}:{int(stat.st_mtime_ns)}:{stat.st_size}")
        payload = "\n".join(sorted(parts))
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def _load_cached(self) -> RepoMap | None:
        if not self.cache_path.exists():
            return None
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return RepoMap.from_dict(data)
        except Exception:
            return None

    def _save_cached(self, repo_map: RepoMap) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(repo_map.to_dict(), indent=2),
                encoding="utf-8",
            )
        except OSError:
            return

    @staticmethod
    def _file_hash(path: Path) -> str:
        try:
            data = path.read_bytes()
        except OSError:
            return ""
        return hashlib.sha1(data).hexdigest()[:12]

    @staticmethod
    def _build_reverse_import_graph(
        files: list[RepoFile],
        import_graph: dict[str, list[str]],
    ) -> dict[str, list[str]]:
        reverse: dict[str, list[str]] = defaultdict(list)
        known_paths = {item.path: item for item in files}
        stems = {Path(item.path).stem: item.path for item in files}
        for rel_path, imports in import_graph.items():
            for imported in imports:
                target = stems.get(imported)
                if target and rel_path not in reverse[target]:
                    reverse[target].append(rel_path)
                elif imported in known_paths and rel_path not in reverse[imported]:
                    reverse[imported].append(rel_path)
        return {key: sorted(value) for key, value in reverse.items()}

    @staticmethod
    def _build_test_mapping(files: list[RepoFile]) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = defaultdict(list)
        non_tests = [item for item in files if not (item.path.startswith("tests/") or "/tests/" in item.path)]
        tests = [item for item in files if item.path.startswith("tests/") or "/tests/" in item.path]
        for test in tests:
            test_name = Path(test.path).stem.lower().replace("test_", "")
            for candidate in non_tests:
                stem = Path(candidate.path).stem.lower()
                if stem == test_name or stem in test_name or test_name in stem:
                    mapping[candidate.path].append(test.path)
                elif any(symbol.lower() in test_name for symbol in candidate.symbols[:6]):
                    mapping[candidate.path].append(test.path)
        return {key: sorted(set(value)) for key, value in mapping.items()}


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_./:-]+", text.lower())
    stop_words = {"the", "and", "that", "with", "from", "into", "this", "what", "where"}
    return {token for token in tokens if len(token) > 2 and token not in stop_words}
