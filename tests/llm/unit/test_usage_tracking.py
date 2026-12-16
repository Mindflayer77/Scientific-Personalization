import pytest

from scientific_personalization.llm.chat_model import ChatCompletion, ChatModel, TokenUsage
from scientific_personalization.llm.usage_tracking import UsageTrackingChatModel

pytestmark = pytest.mark.unit


class ScriptedChatModel(ChatModel):
    def __init__(self, *completions: ChatCompletion):
        self._completions = list(completions)

    def complete(self, system_prompt: str, user_prompt: str) -> ChatCompletion:
        return self._completions.pop(0)


def _completion_using(usage: TokenUsage) -> ChatCompletion:
    return ChatCompletion(answer="answer", reasoning="", usage=usage)


class TestCountingTokens:
    def test_usage_of_all_completions_is_summed_per_kind(self):
        first = TokenUsage(prompt_tokens=1, candidates_tokens=2, thoughts_tokens=3, total_tokens=6)
        second = TokenUsage(
            prompt_tokens=10, candidates_tokens=20, thoughts_tokens=30, total_tokens=60
        )
        chat_model = UsageTrackingChatModel(
            ScriptedChatModel(_completion_using(first), _completion_using(second))
        )

        chat_model.complete("system", "user")
        chat_model.complete("system", "user")

        assert chat_model.total_usage == TokenUsage(
            prompt_tokens=first.prompt_tokens + second.prompt_tokens,
            candidates_tokens=first.candidates_tokens + second.candidates_tokens,
            thoughts_tokens=first.thoughts_tokens + second.thoughts_tokens,
            total_tokens=first.total_tokens + second.total_tokens,
        )

    def test_completions_are_counted(self):
        chat_model = UsageTrackingChatModel(
            ScriptedChatModel(_completion_using(TokenUsage()), _completion_using(TokenUsage()))
        )

        chat_model.complete("system", "user")
        chat_model.complete("system", "user")

        assert chat_model.completion_count == 2


class TestPassingCompletionsThrough:
    def test_the_wrapped_models_completion_is_returned(self):
        completion = _completion_using(TokenUsage())
        chat_model = UsageTrackingChatModel(ScriptedChatModel(completion))

        assert chat_model.complete("system", "user") is completion
