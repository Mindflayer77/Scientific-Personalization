import logging
import random

from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt

from scientific_personalization.clock import Clock
from scientific_personalization.config.yaml_config import YamlConfig
from scientific_personalization.llm.chat_model import ChatCompletion, ChatModel, RateLimitError

logger = logging.getLogger(__name__)


class BackoffSettings(YamlConfig):
    attempts: PositiveInt
    base_delay_seconds: PositiveFloat
    max_jitter_seconds: NonNegativeFloat


class RateLimitRetryingChatModel(ChatModel):
    """Retries a rate-limited completion, doubling the wait after each refusal."""

    def __init__(self, chat_model: ChatModel, backoff: BackoffSettings, clock: Clock):
        self._chat_model = chat_model
        self._backoff = backoff
        self._clock = clock

    def complete(self, system_prompt: str, user_prompt: str) -> ChatCompletion:
        for retry in range(self._backoff.attempts - 1):
            try:
                return self._chat_model.complete(system_prompt, user_prompt)
            except RateLimitError:
                delay = self._delay_before(retry)
                logger.warning("Rate limited; retrying in %.1f s (retry %d)", delay, retry + 1)
                self._clock.sleep(delay)
        return self._chat_model.complete(system_prompt, user_prompt)

    def _delay_before(self, retry: int) -> float:
        exponential_delay = self._backoff.base_delay_seconds * 2**retry
        return exponential_delay + random.uniform(0, self._backoff.max_jitter_seconds)
