from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    candidates_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class ChatCompletion:
    answer: str
    reasoning: str
    usage: TokenUsage


class RateLimitError(Exception):
    """The provider refused a request because too many were sent."""


class ChatModel(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> ChatCompletion: ...
