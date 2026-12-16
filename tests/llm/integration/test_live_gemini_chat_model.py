import os

import pytest
from google import genai

from scientific_personalization.dataset.generation.neutral_question import NeutralQuestionConfig
from scientific_personalization.llm.chat_model import ChatCompletion
from scientific_personalization.llm.gemini import (
    PROJECT_ID_VARIABLE,
    GeminiChatModel,
    GeminiCompletionParser,
    GeminiRequestBuilder,
    ThinkingLevel,
)

pytestmark = [pytest.mark.integration, pytest.mark.live_api]


@pytest.fixture(scope="module")
def live_completion(repository_root) -> ChatCompletion:
    project_id = os.environ.get(PROJECT_ID_VARIABLE)
    if not project_id:
        pytest.skip(f"{PROJECT_ID_VARIABLE} is not set")
    config_file = repository_root / "configs" / "dataset_generation" / "neutral_question.yaml"
    shipped_settings = NeutralQuestionConfig.from_yaml(config_file).chat_model
    settings = shipped_settings.model_copy(update={"thinking_level": ThinkingLevel.low})
    client = genai.Client(vertexai=True, project=project_id, location=settings.location)
    chat_model = GeminiChatModel(client, GeminiRequestBuilder(settings), GeminiCompletionParser())
    return chat_model.complete("Answer with one word.", "What colour is a clear daytime sky?")


class TestCompletingThroughTheRealService:
    def test_the_answer_is_not_empty(self, live_completion):
        assert live_completion.answer.strip()

    def test_token_usage_is_reported(self, live_completion):
        assert live_completion.usage.total_tokens > 0
