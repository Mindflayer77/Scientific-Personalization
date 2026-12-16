from datetime import UTC, datetime, timedelta

import pytest

from scientific_personalization.clock import VirtualClock

pytestmark = pytest.mark.unit

START = datetime(2026, 1, 1, tzinfo=UTC)


class TestTellingTheTime:
    def test_time_stands_still_without_sleeping(self):
        assert VirtualClock(START).now() == START

    def test_sleeping_moves_the_time_forward_by_the_slept_seconds(self):
        clock = VirtualClock(START)

        clock.sleep(1.5)

        assert clock.now() == START + timedelta(seconds=1.5)
