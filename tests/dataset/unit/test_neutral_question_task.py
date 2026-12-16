import json

import pytest
from jinja2 import Template

from scientific_personalization.dataset.generation.neutral_question import NeutralQuestionTask
from scientific_personalization.llm.chat_model import ChatCompletion, ChatModel, TokenUsage
from scientific_personalization.llm.chat_prompt_templates import ChatPromptTemplates
from scientific_personalization.personas.persona import Persona
from scientific_personalization.personas.registry import PersonaRegistry

pytestmark = pytest.mark.unit

PERSONA = Persona(
    persona_id="known_persona",
    display_name="Known Persona",
    core_philosophy="a philosophy",
    areas_of_expertise=[],
    what_i_look_for=["rigour", "data"],
    what_i_reject=[],
    communication_style="a style",
    hypothesis_signature=[],
    vocabulary_markers=["term"],
)
TEMPLATES = ChatPromptTemplates(
    system=Template("system prompt"),
    user=Template(
        "{{ hypothesis }}|{{ context }}|{{ chosen_persona_display_name }}|"
        "{{ chosen_persona_core_philosophy }}|{{ chosen_persona_vocabulary_markers }}|"
        "{{ chosen_persona_what_i_look_for }}"
    ),
)
REASONING = "model reasoning"


class AnsweringChatModel(ChatModel):
    def __init__(self, answer: str):
        self._answer = answer
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> ChatCompletion:
        self.prompts.append((system_prompt, user_prompt))
        return ChatCompletion(answer=self._answer, reasoning=REASONING, usage=TokenUsage())


def _row(hypothesis: object, persona_id: str = PERSONA.persona_id) -> dict:
    return {
        "node_id": "node-1",
        "chosen_hypothesis": hypothesis,
        "chosen_persona": persona_id,
        "context": "  the context  ",
    }


def _task(chat_model: ChatModel) -> NeutralQuestionTask:
    return NeutralQuestionTask(TEMPLATES, PersonaRegistry([PERSONA]), chat_model)


class TestPromptForARow:
    def test_user_prompt_holds_the_hypothesis_stripped_context_and_persona_fields(self):
        chat_model = AnsweringChatModel("{}")

        _task(chat_model).process(_row(" a hypothesis "))

        assert chat_model.prompts == [
            (
                "system prompt",
                "a hypothesis|the context|Known Persona|a philosophy|['term']|['rigour', 'data']",
            )
        ]


class TestJsonAnswer:
    def test_answer_fields_fill_the_added_columns(self):
        answer = {
            "research_question": "a question?",
            "scope_notes": "notes",
            "methodology_terms_avoided": ["térm"],
            "is_answerable": False,
            "unanswerable_reason": "a reason",
        }

        added_values = _task(AnsweringChatModel(json.dumps(answer))).process(_row("hypothesis"))

        assert added_values == {
            "question": "a question?",
            "scope_notes": "notes",
            "methodology_terms_avoided": '["térm"]',
            "question_is_answerable": False,
            "question_unanswerable_reason": "a reason",
            "reasoning_prompt": REASONING,
        }

    def test_missing_fields_take_their_defaults(self):
        answer = json.dumps({"research_question": "a question?"})

        added_values = _task(AnsweringChatModel(answer)).process(_row("hypothesis"))

        assert added_values == {
            "question": "a question?",
            "scope_notes": "",
            "methodology_terms_avoided": "[]",
            "question_is_answerable": True,
            "question_unanswerable_reason": "",
            "reasoning_prompt": REASONING,
        }


class TestPlainTextAnswer:
    def test_the_whole_answer_becomes_the_question(self):
        added_values = _task(AnsweringChatModel("just text")).process(_row("hypothesis"))

        assert added_values["question"] == "just text"


class TestRowWithoutHypothesis:
    @pytest.mark.parametrize("hypothesis", ["", "   ", None], ids=["empty", "blank", "missing"])
    def test_is_left_out(self, hypothesis):
        assert _task(AnsweringChatModel("{}")).process(_row(hypothesis)) is None

    def test_the_model_is_not_asked(self):
        chat_model = AnsweringChatModel("{}")

        _task(chat_model).process(_row(""))

        assert chat_model.prompts == []


class TestRowWithUnknownPersona:
    def test_raises(self):
        with pytest.raises(KeyError):
            _task(AnsweringChatModel("{}")).process(_row("hypothesis", persona_id="unknown"))
