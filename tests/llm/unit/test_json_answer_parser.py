import pytest

from scientific_personalization.llm.response_parsing import JsonAnswerParser

pytestmark = pytest.mark.unit


class TestReadingAJsonObject:
    def test_plain_object_is_read(self):
        assert JsonAnswerParser().parse_object('{"key": "value"}') == {"key": "value"}

    def test_object_in_a_json_code_fence_is_read(self):
        answer = '```json\n{"key": "value"}\n```'

        assert JsonAnswerParser().parse_object(answer) == {"key": "value"}

    def test_object_in_a_bare_code_fence_is_read(self):
        answer = '```\n{"key": "value"}\n```'

        assert JsonAnswerParser().parse_object(answer) == {"key": "value"}


class TestAnswerWithoutAJsonObject:
    @pytest.mark.parametrize(
        "answer",
        ["plain text", "", '["a", "list"]', '"a string"', '{"unterminated": '],
        ids=["text", "empty", "array", "scalar", "malformed"],
    )
    def test_reads_as_an_empty_object(self, answer):
        assert JsonAnswerParser().parse_object(answer) == {}
