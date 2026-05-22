"""Session persistence and resume helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from axon.workspace.models import SessionRecord


class SessionStore:
    """Persist session records outside the workspace."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, session_id: str) -> Path:
        return self.root / f"{session_id}.json"

    def save(self, record: SessionRecord) -> None:
        path = self.path_for(record.session_id)
        path.write_text(
            json.dumps(record.model_dump(mode="json"), indent=2, default=str),
            encoding="utf-8",
        )

    def load(self, session_id: str) -> SessionRecord | None:
        path = self.path_for(session_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return SessionRecord.model_validate(data)
        except Exception:
            return None

    def list_recent(self, limit: int = 10) -> list[SessionRecord]:
        records: list[tuple[float, SessionRecord]] = []
        for path in self.root.glob("*.json"):
            record = self.load(path.stem)
            if record is None:
                continue
            try:
                sort_key = path.stat().st_mtime
            except OSError:
                sort_key = 0.0
            records.append((sort_key, record))
        records.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in records[:limit]]

    def latest_for_workspace(self, workspace_path: str) -> SessionRecord | None:
        normalized = str(Path(workspace_path).resolve())
        for record in self.list_recent(limit=50):
            if str(Path(record.workspace_path).resolve()) == normalized:
                return record
        return None

    @staticmethod
    def workspace_key(workspace_path: str) -> str:
        return hashlib.sha1(str(Path(workspace_path).resolve()).encode("utf-8")).hexdigest()[:12]
