from datetime import UTC, datetime, timedelta

import pytest

from scientific_personalization.clock import VirtualClock
from scientific_personalization.llm.chat_model import (
    ChatCompletion,
    ChatModel,
    RateLimitError,
    TokenUsage,
)
from scientific_personalization.llm.rate_limit_retry import (
    BackoffSettings,
    RateLimitRetryingChatModel,
)

pytestmark = pytest.mark.unit

START = datetime(2026, 1, 1, tzinfo=UTC)
COMPLETION = ChatCompletion(answer="answer", reasoning="", usage=TokenUsage())
BACKOFF = BackoffSettings(attempts=4, base_delay_seconds=5.0, max_jitter_seconds=0.0)


class RefusingChatModel(ChatModel):
    """Raises the scripted errors in turn, then completes."""

    def __init__(self, *errors: Exception):
        self._errors = list(errors)
        self.call_count = 0

    def complete(self, system_prompt: str, user_prompt: str) -> ChatCompletion:
        self.call_count += 1
        if self._errors:
            raise self._errors.pop(0)
        return COMPLETION


class TestCompletionAfterRefusals:
    def test_returns_the_completion_once_the_model_accepts(self):
        chat_model = RateLimitRetryingChatModel(
            RefusingChatModel(RateLimitError(), RateLimitError()), BACKOFF, VirtualClock(START)
        )

        assert chat_model.complete("system", "user") == COMPLETION

    def test_first_wait_is_the_base_delay(self):
        clock = VirtualClock(START)
        chat_model = RateLimitRetryingChatModel(RefusingChatModel(RateLimitError()), BACKOFF, clock)

        chat_model.complete("system", "user")

        assert clock.now() - START == timedelta(seconds=BACKOFF.base_delay_seconds)

    def test_each_further_wait_doubles(self):
        clock = VirtualClock(START)
        chat_model = RateLimitRetryingChatModel(
            RefusingChatModel(RateLimitError(), RateLimitError()), BACKOFF, clock
        )
        first_wait = BACKOFF.base_delay_seconds
        second_wait = 2 * first_wait

        chat_model.complete("system", "user")

        assert clock.now() - START == timedelta(seconds=first_wait + second_wait)


class TestRefusedOnEveryAttempt:
    def test_gives_up_after_the_configured_attempts_and_raises(self):
        refusing = RefusingChatModel(*(RateLimitError() for _ in range(BACKOFF.attempts)))
        chat_model = RateLimitRetryingChatModel(refusing, BACKOFF, VirtualClock(START))

        with pytest.raises(RateLimitError):
            chat_model.complete("system", "user")

        assert refusing.call_count == BACKOFF.attempts


class TestOtherFailures:
    def test_are_raised_without_retrying(self):
        refusing = RefusingChatModel(ValueError("broken request"))
        chat_model = RateLimitRetryingChatModel(refusing, BACKOFF, VirtualClock(START))

        with pytest.raises(ValueError):
            chat_model.complete("system", "user")

        assert refusing.call_count == 1
