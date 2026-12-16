import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

MANIFEST_SUFFIX = ".runs.jsonl"


@dataclass(frozen=True)
class SourceRevision:
    commit: str | None
    has_uncommitted_changes: bool | None


@dataclass(frozen=True)
class RunRecord:
    command: str
    started_at: datetime
    source_revision: SourceRevision
    settings: dict[str, Any]


class GitRepository:
    def __init__(self, root: Path):
        self._root = root

    def read_revision(self) -> SourceRevision:
        """Reads the checked-out commit; both fields are None outside a git repository."""
        try:
            commit = self._git("rev-parse", "HEAD")
            changed_files = self._git("status", "--porcelain", "--untracked-files=no")
        except (OSError, subprocess.CalledProcessError):
            return SourceRevision(commit=None, has_uncommitted_changes=None)
        return SourceRevision(commit=commit, has_uncommitted_changes=bool(changed_files))

    def _git(self, *arguments: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(self._root), *arguments],
            capture_output=True,
            text=True,
            check=True,
        )
        return completed.stdout.strip()


class RunManifest:
    """One JSON line per run of a command, kept next to the command's output."""

    def __init__(self, path: Path):
        self._path = path

    @classmethod
    def beside(cls, output_path: Path) -> "RunManifest":
        return cls(output_path.with_name(output_path.name + MANIFEST_SUFFIX))

    @property
    def path(self) -> Path:
        return self._path

    def append(self, record: RunRecord) -> None:
        entry = {
            "command": record.command,
            "started_at": record.started_at.isoformat(),
            "git_commit": record.source_revision.commit,
            "uncommitted_changes": record.source_revision.has_uncommitted_changes,
            "settings": record.settings,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as manifest_file:
            manifest_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
