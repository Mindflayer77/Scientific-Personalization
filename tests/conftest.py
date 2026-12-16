from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPOSITORY_ROOT / "data"
CHARACTERIZATION_ROOT = REPOSITORY_ROOT / "tests" / "fixtures" / "characterization"
LIVE_API_OPTION = "--run-live-api"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        LIVE_API_OPTION, action="store_true", help="also run the tests that call paid APIs"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption(LIVE_API_OPTION):
        return
    skip_live_api = pytest.mark.skip(reason=f"calls a paid API; run with {LIVE_API_OPTION}")
    for item in items:
        if item.get_closest_marker("live_api"):
            item.add_marker(skip_live_api)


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
