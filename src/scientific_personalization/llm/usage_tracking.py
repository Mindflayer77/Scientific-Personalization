import threading

from scientific_personalization.llm.chat_model import ChatCompletion, ChatModel, TokenUsage


class UsageTrackingChatModel(ChatModel):
    def __init__(self, chat_model: ChatModel):
        self._chat_model = chat_model
        self._lock = threading.Lock()
        self._total_usage = TokenUsage()
        self._completion_count = 0

    @property
    def total_usage(self) -> TokenUsage:
        return self._total_usage

    @property
    def completion_count(self) -> int:
        return self._completion_count

    def complete(self, system_prompt: str, user_prompt: str) -> ChatCompletion:
        completion = self._chat_model.complete(system_prompt, user_prompt)
        with self._lock:
            self._add_usage(completion.usage)
        return completion

    def _add_usage(self, usage: TokenUsage) -> None:
        total = self._total_usage
        self._total_usage = TokenUsage(
            prompt_tokens=total.prompt_tokens + usage.prompt_tokens,
            candidates_tokens=total.candidates_tokens + usage.candidates_tokens,
            thoughts_tokens=total.thoughts_tokens + usage.thoughts_tokens,
            total_tokens=total.total_tokens + usage.total_tokens,
        )
        self._completion_count += 1
