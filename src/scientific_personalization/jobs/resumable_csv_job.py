import csv
import logging
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import pandas as pd
from tqdm import tqdm

from scientific_personalization.jobs.row_task import RowTask

logger = logging.getLogger(__name__)

RowKey = tuple[str, ...]


@dataclass(frozen=True)
class JobFiles:
    input_path: Path
    output_path: Path


@dataclass(frozen=True)
class JobOutcome:
    written_count: int
    skipped_count: int
    failed_count: int


class ResumableCsvJob:
    """Runs a task on every input row whose key is not yet in the output, appending the results.

    Input values reach the task and the output as pandas reads them. A row whose task fails
    is logged and not written, so a later run retries it.
    """

    def __init__(self, task: RowTask, concurrency: int):
        self._task = task
        self._concurrency = concurrency

    def run(self, files: JobFiles) -> JobOutcome:
        input_rows = pd.read_csv(files.input_path)
        pending_rows = self._select_pending_rows(input_rows, files.output_path)
        output_columns = [*input_rows.columns, *self._task.added_columns]
        files.output_path.parent.mkdir(parents=True, exist_ok=True)
        with files.output_path.open("a", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=output_columns, extrasaction="ignore")
            if output_file.tell() == 0:
                writer.writeheader()
            return self._process_rows(pending_rows, writer, output_file)

    def _select_pending_rows(self, input_rows: pd.DataFrame, output_path: Path) -> list[dict]:
        processed_keys = self._read_processed_keys(output_path)
        rows = (row.to_dict() for _, row in input_rows.iterrows())
        return [row for row in rows if self._key_of(row) not in processed_keys]

    def _read_processed_keys(self, output_path: Path) -> set[RowKey]:
        if not output_path.exists():
            return set()
        with output_path.open(encoding="utf-8", newline="") as output_file:
            return {self._key_of(row) for row in csv.DictReader(output_file)}

    def _key_of(self, row: Mapping[str, Any]) -> RowKey:
        return tuple(str(row.get(column, "")).strip() for column in self._task.key_columns)

    def _process_rows(
        self, rows: list[dict], writer: csv.DictWriter, output_file: TextIO
    ) -> JobOutcome:
        written_count = skipped_count = failed_count = 0
        with ThreadPoolExecutor(max_workers=self._concurrency) as executor:
            row_by_future: dict[Future, dict] = {
                executor.submit(self._task.process, row): row for row in rows
            }
            for future in tqdm(as_completed(row_by_future), total=len(row_by_future)):
                row = row_by_future[future]
                try:
                    added_values = future.result()
                except Exception:
                    logger.exception("Row %s failed and was not written", self._key_of(row))
                    failed_count += 1
                    continue
                if added_values is None:
                    skipped_count += 1
                    continue
                writer.writerow({**row, **added_values})
                output_file.flush()
                written_count += 1
        return JobOutcome(written_count, skipped_count, failed_count)
