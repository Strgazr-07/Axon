"""State management components for axon."""

from axon.state.conflict_detector import ConflictReport, FileConflictDetector
from axon.state.git_manager import GitMergeResult, GitStateManager, TaskGitContext
from axon.state.lock_manager import ResourceLock, ResourceLockManager

__all__ = [
    "ConflictReport",
    "FileConflictDetector",
    "GitMergeResult",
    "GitStateManager",
    "ResourceLock",
    "ResourceLockManager",
    "TaskGitContext",
]
