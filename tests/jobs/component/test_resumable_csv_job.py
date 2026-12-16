import csv
from pathlib import Path
from typing import Any

import pytest

from scientific_personalization.jobs.resumable_csv_job import JobFiles, ResumableCsvJob
from scientific_personalization.jobs.row_task import RowTask

pytestmark = pytest.mark.component

INPUT_COLUMNS = ["row_id", "text"]


class LabellingTask(RowTask):
    """Adds a label per row; rows can be set up to be left out or to fail."""

    key_columns = ("row_id",)
    added_columns = ("label",)

    def __init__(self, left_out_ids: set[str], failing_ids: set[str]):
        self._left_out_ids = left_out_ids
        self._failing_ids = failing_ids
        self.processed_ids: list[str] = []

    def process(self, row: dict[str, Any]) -> dict[str, Any] | None:
        row_id = row["row_id"]
        self.processed_ids.append(row_id)
        if row_id in self._failing_ids:
            raise RuntimeError(f"row {row_id} failed")
        if row_id in self._left_out_ids:
            return None
        return {"label": _label_of(row_id)}


def _label_of(row_id: str) -> str:
    return f"label of {row_id}"


def _write_input(path: Path, row_ids: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=INPUT_COLUMNS)
        writer.writeheader()
        writer.writerows({"row_id": row_id, "text": f"text {row_id}"} for row_id in row_ids)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def files(tmp_path) -> JobFiles:
    return JobFiles(tmp_path / "input.csv", tmp_path / "out" / "output.csv")


class TestFirstRun:
    def test_output_has_the_input_columns_then_the_added_ones(self, files):
        _write_input(files.input_path, ["a"])

        ResumableCsvJob(LabellingTask(set(), set()), concurrency=1).run(files)

        assert list(_read_rows(files.output_path)[0]) == [*INPUT_COLUMNS, "label"]

    def test_every_row_is_written_with_its_added_values(self, files):
        row_ids = ["a", "b", "c"]
        _write_input(files.input_path, row_ids)

        ResumableCsvJob(LabellingTask(set(), set()), concurrency=2).run(files)

        label_by_row_id = {row["row_id"]: row["label"] for row in _read_rows(files.output_path)}
        assert label_by_row_id == {row_id: _label_of(row_id) for row_id in row_ids}


class TestResumedRun:
    def test_rows_already_in_the_output_are_not_processed_again(self, files):
        _write_input(files.input_path, ["a"])
        ResumableCsvJob(LabellingTask(set(), set()), concurrency=1).run(files)
        _write_input(files.input_path, ["a", "b"])
        resumed_task = LabellingTask(set(), set())

        ResumableCsvJob(resumed_task, concurrency=1).run(files)

        assert resumed_task.processed_ids == ["b"]

    def test_the_header_is_written_once(self, files):
        _write_input(files.input_path, ["a"])
        ResumableCsvJob(LabellingTask(set(), set()), concurrency=1).run(files)
        _write_input(files.input_path, ["a", "b"])

        ResumableCsvJob(LabellingTask(set(), set()), concurrency=1).run(files)

        assert [row["row_id"] for row in _read_rows(files.output_path)] == ["a", "b"]


class TestRowLeftOutByTheTask:
    def test_is_not_written(self, files):
        _write_input(files.input_path, ["kept", "left out"])

        ResumableCsvJob(LabellingTask({"left out"}, set()), concurrency=1).run(files)

        assert [row["row_id"] for row in _read_rows(files.output_path)] == ["kept"]

    def test_is_counted_as_left_out(self, files):
        _write_input(files.input_path, ["kept", "left out"])

        outcome = ResumableCsvJob(LabellingTask({"left out"}, set()), concurrency=1).run(files)

        assert outcome.skipped_count == 1


class TestFailingRow:
    def test_is_not_written_while_the_other_rows_are(self, files):
        _write_input(files.input_path, ["ok", "broken", "also ok"])

        ResumableCsvJob(LabellingTask(set(), {"broken"}), concurrency=1).run(files)

        written_ids = {row["row_id"] for row in _read_rows(files.output_path)}
        assert written_ids == {"ok", "also ok"}

    def test_is_counted_as_failed(self, files):
        _write_input(files.input_path, ["ok", "broken"])

        outcome = ResumableCsvJob(LabellingTask(set(), {"broken"}), concurrency=1).run(files)

        assert outcome.failed_count == 1

    def test_is_retried_by_the_next_run(self, files):
        _write_input(files.input_path, ["ok", "broken"])
        ResumableCsvJob(LabellingTask(set(), {"broken"}), concurrency=1).run(files)
        retrying_task = LabellingTask(set(), set())

        ResumableCsvJob(retrying_task, concurrency=1).run(files)

        assert retrying_task.processed_ids == ["broken"]
