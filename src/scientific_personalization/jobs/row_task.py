from typing import Any, Protocol


class RowTask(Protocol):
    key_columns: tuple[str, ...]
    added_columns: tuple[str, ...]

    def process(self, row: dict[str, Any]) -> dict[str, Any] | None:
        """Returns the values of the added columns, or None to leave the row out."""
        ...
