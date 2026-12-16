import pytest
from google.genai.types import (
    Candidate,
    Content,
    GenerateContentResponse,
    GenerateContentResponseUsageMetadata,
    Part,
)

from scientific_personalization.llm.chat_model import TokenUsage
from scientific_personalization.llm.gemini import GeminiCompletionParser

pytestmark = pytest.mark.unit


def _response_with_parts(*parts: Part) -> GenerateContentResponse:
    return GenerateContentResponse(candidates=[Candidate(content=Content(parts=list(parts)))])


class TestSeparatingReasoningFromAnswer:
    def test_thought_parts_become_the_reasoning_and_the_others_the_answer(self):
        response = _response_with_parts(Part(text="thinking", thought=True), Part(text="answer"))

        completion = GeminiCompletionParser().parse(response)

        assert (completion.reasoning, completion.answer) == ("thinking", "answer")

    def test_several_parts_are_joined_by_a_blank_line(self):
        response = _response_with_parts(Part(text="first"), Part(text="second"))

        completion = GeminiCompletionParser().parse(response)

        assert completion.answer == "first\n\nsecond"

    def test_parts_without_text_are_left_out(self):
        response = _response_with_parts(Part(text="first"), Part(text=""), Part(text="second"))

        completion = GeminiCompletionParser().parse(response)

        assert completion.answer == "first\n\nsecond"


class TestResponseWithoutCandidates:
    def test_answer_and_reasoning_are_empty(self):
        completion = GeminiCompletionParser().parse(GenerateContentResponse(candidates=[]))

        assert (completion.answer, completion.reasoning) == ("", "")


class TestReadingTokenUsage:
    def test_reported_counts_are_kept(self):
        usage = TokenUsage(
            prompt_tokens=11, candidates_tokens=7, thoughts_tokens=5, total_tokens=23
        )
        response = GenerateContentResponse(
            candidates=[],
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=usage.prompt_tokens,
                candidates_token_count=usage.candidates_tokens,
                thoughts_token_count=usage.thoughts_tokens,
                total_token_count=usage.total_tokens,
            ),
        )

        assert GeminiCompletionParser().parse(response).usage == usage

    def test_missing_usage_counts_as_zero(self):
        completion = GeminiCompletionParser().parse(GenerateContentResponse(candidates=[]))

        assert completion.usage == TokenUsage()
