import json
import logging
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from pydantic import PositiveInt

from scientific_personalization.config.yaml_config import YamlConfig
from scientific_personalization.jobs.row_task import RowTask
from scientific_personalization.llm.chat_model import ChatModel
from scientific_personalization.llm.chat_prompt_templates import ChatPromptTemplates
from scientific_personalization.llm.gemini import GeminiSettings
from scientific_personalization.llm.rate_limit_retry import BackoffSettings
from scientific_personalization.llm.response_parsing import JsonAnswerParser
from scientific_personalization.personas.persona import Persona
from scientific_personalization.personas.registry import PersonaRegistry

logger = logging.getLogger(__name__)

SYSTEM_TEMPLATE_NAME = "prompts_2/question_system.j2"
USER_TEMPLATE_NAME = "prompts_2/question_user.j2"


class NeutralQuestionConfig(YamlConfig):
    chat_model: GeminiSettings
    rate_limit_backoff: BackoffSettings
    concurrency: PositiveInt


class NeutralQuestionTask(RowTask):
    """Asks for the research question a preliminary hypothesis answers, phrased without the
    vocabulary of the persona that wrote it."""

    key_columns = ("node_id", "chosen_persona", "rejected_persona")
    added_columns = (
        "question",
        "scope_notes",
        "methodology_terms_avoided",
        "question_is_answerable",
        "question_unanswerable_reason",
        "reasoning_prompt",
    )

    def __init__(
        self, templates: ChatPromptTemplates, personas: PersonaRegistry, chat_model: ChatModel
    ):
        self._templates = templates
        self._personas = personas
        self._chat_model = chat_model
        self._answer_parser = JsonAnswerParser()

    @classmethod
    def from_templates_root(
        cls, templates_root: Path, personas: PersonaRegistry, chat_model: ChatModel
    ) -> "NeutralQuestionTask":
        environment = Environment(
            loader=FileSystemLoader(templates_root), keep_trailing_newline=True
        )
        templates = ChatPromptTemplates.load(environment, SYSTEM_TEMPLATE_NAME, USER_TEMPLATE_NAME)
        return cls(templates, personas, chat_model)

    def process(self, row: dict[str, Any]) -> dict[str, Any] | None:
        hypothesis = str(row.get("chosen_hypothesis") or "").strip()
        if not hypothesis:
            logger.warning("Empty hypothesis for node %s; row left out", row.get("node_id"))
            return None
        persona = self._personas.get(str(row.get("chosen_persona") or "").strip())
        completion = self._chat_model.complete(
            self._templates.system.render(), self._render_user_prompt(row, hypothesis, persona)
        )
        answer = self._answer_parser.parse_object(completion.answer)
        return {
            "question": answer.get("research_question", "") or completion.answer,
            "scope_notes": answer.get("scope_notes", ""),
            "methodology_terms_avoided": json.dumps(
                answer.get("methodology_terms_avoided", []), ensure_ascii=False
            ),
            "question_is_answerable": answer.get("is_answerable", True),
            "question_unanswerable_reason": answer.get("unanswerable_reason", ""),
            "reasoning_prompt": completion.reasoning,
        }

    def _render_user_prompt(self, row: dict[str, Any], hypothesis: str, persona: Persona) -> str:
        return self._templates.user.render(
            hypothesis=hypothesis,
            context=str(row.get("context") or "").strip(),
            chosen_persona_display_name=persona.display_name,
            chosen_persona_core_philosophy=persona.core_philosophy,
            chosen_persona_vocabulary_markers=persona.vocabulary_markers,
            chosen_persona_what_i_look_for=persona.what_i_look_for,
        )
