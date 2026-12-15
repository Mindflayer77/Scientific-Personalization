from pathlib import Path

import pytest

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="session")
def data_root() -> Path:
    if not DATA_ROOT.is_dir():
        pytest.skip(f"local data root not found: {DATA_ROOT}")
    return DATA_ROOT
