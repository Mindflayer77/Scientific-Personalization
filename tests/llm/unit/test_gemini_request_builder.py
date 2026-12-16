import pytest
from google.genai.types import ThinkingConfig

from scientific_personalization.llm.gemini import (
    DYNAMIC_THINKING_BUDGET,
    GeminiRequestBuilder,
    GeminiSettings,
    ThinkingLevel,
)

pytestmark = pytest.mark.unit


def _settings(thinking_level: ThinkingLevel | None) -> GeminiSettings:
    return GeminiSettings(model="a-model", thinking_level=thinking_level, location="a-location")


class TestPlacingThePrompts:
    def test_user_prompt_is_the_contents_and_system_prompt_the_instruction(self):
        request = GeminiRequestBuilder(_settings(None)).build("system", "user")

        assert (request.contents, request.config.system_instruction) == ("user", "system")

    def test_request_names_the_configured_model(self):
        settings = _settings(None)

        assert GeminiRequestBuilder(settings).build("system", "user").model == settings.model


class TestRequestingThoughts:
    def test_configured_thinking_level_is_requested_with_thoughts_included(self):
        request = GeminiRequestBuilder(_settings(ThinkingLevel.high)).build("system", "user")

        assert request.config.thinking_config == ThinkingConfig(
            include_thoughts=True, thinking_level=ThinkingLevel.high
        )

    def test_without_a_thinking_level_the_model_chooses_its_thinking_budget(self):
        request = GeminiRequestBuilder(_settings(None)).build("system", "user")

        assert request.config.thinking_config == ThinkingConfig(
            include_thoughts=True, thinking_budget=DYNAMIC_THINKING_BUDGET
        )
