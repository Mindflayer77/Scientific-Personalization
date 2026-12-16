from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from google import genai
from google.genai.errors import APIError
from google.genai.types import (
    GenerateContentConfig,
    GenerateContentResponse,
    Part,
    ThinkingConfig,
)

from scientific_personalization.config.yaml_config import YamlConfig
from scientific_personalization.llm.chat_model import (
    ChatCompletion,
    ChatModel,
    RateLimitError,
    TokenUsage,
)

PROJECT_ID_VARIABLE = "GEMINI_PROJECT_ID_2"
DYNAMIC_THINKING_BUDGET = -1


class ThinkingLevel(StrEnum):
    low = "low"
    medium = "medium"
    high = "high"


class GeminiSettings(YamlConfig):
    model: str
    thinking_level: ThinkingLevel | None
    location: str


@dataclass(frozen=True)
class GeminiRequest:
    model: str
    contents: str
    config: GenerateContentConfig


class GeminiRequestBuilder:
    def __init__(self, settings: GeminiSettings):
        self._settings = settings

    def build(self, system_prompt: str, user_prompt: str) -> GeminiRequest:
        return GeminiRequest(
            model=self._settings.model,
            contents=user_prompt,
            config=GenerateContentConfig(
                system_instruction=system_prompt, thinking_config=self._thinking_config()
            ),
        )

    def _thinking_config(self) -> ThinkingConfig:
        if self._settings.thinking_level is None:
            return ThinkingConfig(include_thoughts=True, thinking_budget=DYNAMIC_THINKING_BUDGET)
        return ThinkingConfig(include_thoughts=True, thinking_level=self._settings.thinking_level)


class GeminiCompletionParser:
    def parse(self, response: GenerateContentResponse) -> ChatCompletion:
        parts = self._first_candidate_parts(response)
        return ChatCompletion(
            answer=self._join_texts(part for part in parts if not part.thought),
            reasoning=self._join_texts(part for part in parts if part.thought),
            usage=self._read_usage(response),
        )

    @staticmethod
    def _first_candidate_parts(response: GenerateContentResponse) -> list[Part]:
        if not response.candidates:
            return []
        content = response.candidates[0].content
        return (content.parts if content else None) or []

    @staticmethod
    def _join_texts(parts: Iterable[Part]) -> str:
        return "\n\n".join(part.text for part in parts if part.text)

    @staticmethod
    def _read_usage(response: GenerateContentResponse) -> TokenUsage:
        metadata = response.usage_metadata
        if metadata is None:
            return TokenUsage()
        return TokenUsage(
            prompt_tokens=metadata.prompt_token_count or 0,
            candidates_tokens=metadata.candidates_token_count or 0,
            thoughts_tokens=metadata.thoughts_token_count or 0,
            total_tokens=metadata.total_token_count or 0,
        )


class GeminiChatModel(ChatModel):
    """Sends built requests through the Gemini SDK; covered only by the live API test."""

    def __init__(
        self,
        client: genai.Client,
        request_builder: GeminiRequestBuilder,
        parser: GeminiCompletionParser,
    ):
        self._client = client
        self._request_builder = request_builder
        self._parser = parser

    def complete(self, system_prompt: str, user_prompt: str) -> ChatCompletion:
        request = self._request_builder.build(system_prompt, user_prompt)
        try:
            response = self._client.models.generate_content(
                model=request.model, contents=request.contents, config=request.config
            )
        except APIError as error:
            if error.code == HTTPStatus.TOO_MANY_REQUESTS:
                raise RateLimitError(str(error)) from error
            raise
        return self._parser.parse(response)
