import json
from datetime import UTC, datetime

import pytest

from scientific_personalization.jobs.run_manifest import (
    MANIFEST_SUFFIX,
    RunManifest,
    RunRecord,
    SourceRevision,
)

pytestmark = pytest.mark.component


def _record(command: str) -> RunRecord:
    return RunRecord(
        command=command,
        started_at=datetime(2026, 1, 1, 12, 30, tzinfo=UTC),
        source_revision=SourceRevision(commit="abc123", has_uncommitted_changes=False),
        settings={"model": "a-model", "concurrency": 2},
    )


def _read_entries(manifest: RunManifest) -> list[dict]:
    return [json.loads(line) for line in manifest.path.read_text(encoding="utf-8").splitlines()]


class TestPlacingTheManifest:
    def test_sits_next_to_the_output_under_its_name(self, tmp_path):
        output_path = tmp_path / "questions.csv"

        manifest = RunManifest.beside(output_path)

        assert manifest.path == tmp_path / f"questions.csv{MANIFEST_SUFFIX}"


class TestRecordingARun:
    def test_entry_holds_the_command_time_revision_and_settings(self, tmp_path):
        manifest = RunManifest.beside(tmp_path / "out" / "questions.csv")
        record = _record("a-command")

        manifest.append(record)

        assert _read_entries(manifest) == [
            {
                "command": record.command,
                "started_at": record.started_at.isoformat(),
                "git_commit": record.source_revision.commit,
                "uncommitted_changes": record.source_revision.has_uncommitted_changes,
                "settings": record.settings,
            }
        ]

    def test_every_run_adds_its_own_entry(self, tmp_path):
        manifest = RunManifest.beside(tmp_path / "questions.csv")

        manifest.append(_record("first"))
        manifest.append(_record("second"))

        assert [entry["command"] for entry in _read_entries(manifest)] == ["first", "second"]
