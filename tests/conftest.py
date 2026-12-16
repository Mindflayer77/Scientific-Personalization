from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPOSITORY_ROOT / "data"
CHARACTERIZATION_ROOT = REPOSITORY_ROOT / "tests" / "fixtures" / "characterization"


@pytest.fixture(scope="session")
def repository_root() -> Path:
    return REPOSITORY_ROOT


@pytest.fixture(scope="session")
def data_root() -> Path:
    if not DATA_ROOT.is_dir():
        pytest.skip(f"local data root not found: {DATA_ROOT}")
    return DATA_ROOT


@pytest.fixture(scope="session")
def characterization_root() -> Path:
    if not CHARACTERIZATION_ROOT.is_dir():
        pytest.skip(f"local characterization fixtures not found: {CHARACTERIZATION_ROOT}")
    return CHARACTERIZATION_ROOT
