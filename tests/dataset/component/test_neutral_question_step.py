import csv
import json
from pathlib import Path

import pytest

from scientific_personalization.dataset.generation.neutral_question import (
    NeutralQuestionConfig,
    NeutralQuestionTask,
)
from scientific_personalization.jobs.resumable_csv_job import JobFiles, ResumableCsvJob
from scientific_personalization.llm.chat_model import ChatCompletion, ChatModel, TokenUsage
from scientific_personalization.llm.gemini import GeminiRequestBuilder
from scientific_personalization.personas.registry import PersonaRegistry

pytestmark = pytest.mark.component

CONFIG_PATH = Path("configs") / "dataset_generation" / "neutral_question.yaml"
TEMPLATES_PATH = Path("prompt_templates") / "data_generation"
PERSONAS_PATH = Path("personas") / "personas_all.json"


class AnswerReplayingChatModel(ChatModel):
    """Answers in call order and records every prompt."""

    def __init__(self, completions: list[ChatCompletion]):
        self._completions = list(completions)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> ChatCompletion:
        self.prompts.append((system_prompt, user_prompt))
        return self._completions.pop(0)


def _recorded_answer(output_row: dict[str, str]) -> ChatCompletion:
    answer = {
        "research_question": output_row["question"],
        "scope_notes": output_row["scope_notes"],
        "methodology_terms_avoided": json.loads(output_row["methodology_terms_avoided"]),
        "is_answerable": output_row["question_is_answerable"] == str(True),
        "unanswerable_reason": output_row["question_unanswerable_reason"],
    }
    return ChatCompletion(
        answer=json.dumps(answer, ensure_ascii=False),
        reasoning=output_row["reasoning_prompt"],
        usage=TokenUsage(),
    )


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _by_node_id(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: row["node_id"])


@pytest.fixture(scope="module")
def recorded(characterization_root) -> dict:
    fixture_file = characterization_root / "dataset_generation" / "neutral_questions.json"
    return json.loads(fixture_file.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def step_run(recorded, repository_root, tmp_path_factory) -> tuple[ChatModel, list[dict]]:
    """Runs the step once on the recorded input, answering each row as the recording did."""
    run_folder = tmp_path_factory.mktemp("step")
    files = JobFiles(run_folder / "input.csv", run_folder / "output.csv")
    _write_csv(files.input_path, recorded["input_columns"], recorded["input_rows"])
    output_row_by_node_id = {row["node_id"]: row for row in recorded["output_rows"]}
    chat_model = AnswerReplayingChatModel(
        [_recorded_answer(output_row_by_node_id[row["node_id"]]) for row in recorded["input_rows"]]
    )
    task = NeutralQuestionTask.from_templates_root(
        repository_root / TEMPLATES_PATH,
        PersonaRegistry.load(repository_root / PERSONAS_PATH),
        chat_model,
    )

    ResumableCsvJob(task, concurrency=1).run(files)

    with files.output_path.open(encoding="utf-8", newline="") as file:
        return chat_model, list(csv.DictReader(file))


class TestGeneratingQuestionsForTheRecordedRows:
    def test_prompts_equal_the_recorded_ones(self, step_run, recorded):
        chat_model, _ = step_run
        recorded_prompts = [
            (request["config"]["system_instruction"], request["contents"])
            for request in recorded["requests"]
        ]

        assert sorted(chat_model.prompts) == sorted(recorded_prompts)

    def test_written_rows_equal_the_recorded_ones(self, step_run, recorded):
        _, written_rows = step_run

        assert _by_node_id(written_rows) == _by_node_id(recorded["output_rows"])

    def test_written_columns_keep_the_recorded_order(self, step_run, recorded):
        _, written_rows = step_run

        assert list(written_rows[0]) == recorded["output_columns"]


class TestRequestsSentToGemini:
    def test_shipped_config_builds_the_recorded_requests(self, recorded, repository_root):
        settings = NeutralQuestionConfig.from_yaml(repository_root / CONFIG_PATH).chat_model
        builder = GeminiRequestBuilder(settings)

        built_requests = []
        for recorded_request in recorded["requests"]:
            request = builder.build(
                recorded_request["config"]["system_instruction"], recorded_request["contents"]
            )
            built_requests.append(
                {
                    "model": request.model,
                    "contents": request.contents,
                    "config": request.config.model_dump(exclude_none=True, mode="json"),
                }
            )

        assert built_requests == recorded["requests"]


class TestShippedConfig:
    def test_loads(self, repository_root):
        assert NeutralQuestionConfig.from_yaml(repository_root / CONFIG_PATH).concurrency > 0
