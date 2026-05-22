"""
Rollback Engine — filesystem snapshot and restore.

Snapshots filesystem state before every task. Restores on failure
in seconds. Provides diff capability for auditing.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Snapshot:
    """A filesystem state snapshot."""
    snapshot_id: str
    task_id: str
    paths: list[str]
    file_contents: dict[str, bytes] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


@dataclass
class RestoreResult:
    """Result of a snapshot restore."""
    files_restored: int
    snapshot_id: str
    success: bool = True
    errors: list[str] = field(default_factory=list)


@dataclass
class FileDiff:
    """Diff between snapshot state and current state."""
    modified_files: list[str] = field(default_factory=list)
    new_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    unchanged_files: list[str] = field(default_factory=list)


class RollbackEngine:
    """
    Snapshots filesystem state before every task.
    Restores on failure in seconds.
    """

    def __init__(self, storage_dir: str | None = None) -> None:
        self.storage_dir = storage_dir or os.path.join(tempfile.gettempdir(), "axon_snapshots")
        os.makedirs(self.storage_dir, exist_ok=True)
        self._snapshots: dict[str, Snapshot] = {}

    def snapshot(self, paths: list[str], task_id: str) -> str:
        """
        Create a snapshot of the specified filesystem paths.

        Args:
            paths: List of file or directory paths to snapshot
            task_id: ID of the task this snapshot is for

        Returns:
            snapshot_id that can be used to restore
        """
        snapshot_id = f"snapshot_{task_id}_{int(time.time())}"
        file_contents: dict[str, bytes] = {}

        for path in paths:
            if os.path.isfile(path):
                try:
                    with open(path, "rb") as f:
                        file_contents[path] = f.read()
                except (OSError, PermissionError) as e:
                    logger.warning(f"Could not snapshot {path}: {e}")
            elif os.path.isdir(path):
                for root, _, files in os.walk(path):
                    for fname in files:
                        fpath = os.path.join(root, fname)
                        try:
                            with open(fpath, "rb") as f:
                                file_contents[fpath] = f.read()
                        except (OSError, PermissionError) as e:
                            logger.warning(f"Could not snapshot {fpath}: {e}")

        snapshot = Snapshot(
            snapshot_id=snapshot_id,
            task_id=task_id,
            paths=paths,
            file_contents=file_contents,
        )
        self._snapshots[snapshot_id] = snapshot

        logger.info(
            f"Snapshot created: {snapshot_id} ({len(file_contents)} files)"
        )
        return snapshot_id

    def restore(self, snapshot_id: str) -> RestoreResult:
        """
        Restore filesystem to a snapshot state.

        Args:
            snapshot_id: The snapshot to restore

        Returns:
            RestoreResult with details of the restoration
        """
        snapshot = self._snapshots.get(snapshot_id)
        if not snapshot:
            return RestoreResult(
                files_restored=0,
                snapshot_id=snapshot_id,
                success=False,
                errors=[f"Snapshot {snapshot_id} not found"],
            )

        errors: list[str] = []
        restored = 0

        for path, content in snapshot.file_contents.items():
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(content)
                restored += 1
            except (OSError, PermissionError) as e:
                errors.append(f"Failed to restore {path}: {e}")

        logger.info(
            f"Snapshot restored: {snapshot_id} ({restored} files, {len(errors)} errors)"
        )

        return RestoreResult(
            files_restored=restored,
            snapshot_id=snapshot_id,
            success=len(errors) == 0,
            errors=errors,
        )

    def diff(self, snapshot_id: str) -> FileDiff:
        """
        Compare current filesystem state against a snapshot.

        Returns:
            FileDiff showing what changed since the snapshot was taken
        """
        snapshot = self._snapshots.get(snapshot_id)
        if not snapshot:
            return FileDiff()

        diff = FileDiff()

        for path, original_content in snapshot.file_contents.items():
            if os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        current_content = f.read()
                    if current_content != original_content:
                        diff.modified_files.append(path)
                    else:
                        diff.unchanged_files.append(path)
                except (OSError, PermissionError):
                    diff.modified_files.append(path)
            else:
                diff.deleted_files.append(path)

        return diff

    def cleanup(self, snapshot_id: str) -> None:
        """Remove a snapshot from memory."""
        self._snapshots.pop(snapshot_id, None)
