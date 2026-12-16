from pathlib import Path

from google import genai

from scientific_personalization.clock import Clock
from scientific_personalization.dataset.generation.neutral_question import (
    NeutralQuestionConfig,
    NeutralQuestionTask,
)
from scientific_personalization.jobs.resumable_csv_job import JobFiles, ResumableCsvJob
from scientific_personalization.jobs.run_manifest import GitRepository, RunRecord
from scientific_personalization.llm.chat_model import ChatModel
from scientific_personalization.llm.gemini import (
    GeminiChatModel,
    GeminiCompletionParser,
    GeminiRequestBuilder,
)
from scientific_personalization.llm.rate_limit_retry import RateLimitRetryingChatModel
from scientific_personalization.llm.usage_tracking import UsageTrackingChatModel
from scientific_personalization.personas.registry import PersonaRegistry

COMMAND_NAME = "generate_neutral_questions"


class NeutralQuestionJobBuilder:
    def __init__(self, config: NeutralQuestionConfig, clock: Clock, repository_root: Path):
        self._config = config
        self._clock = clock
        self._repository_root = repository_root

    def build_chat_model(self, project_id: str) -> UsageTrackingChatModel:
        settings = self._config.chat_model
        client = genai.Client(vertexai=True, project=project_id, location=settings.location)
        gemini = GeminiChatModel(client, GeminiRequestBuilder(settings), GeminiCompletionParser())
        retrying = RateLimitRetryingChatModel(gemini, self._config.rate_limit_backoff, self._clock)
        return UsageTrackingChatModel(retrying)

    def build_job(self, chat_model: ChatModel) -> ResumableCsvJob:
        personas = PersonaRegistry.load(self._repository_root / "personas" / "personas_all.json")
        task = NeutralQuestionTask.from_templates_root(
            self._repository_root / "prompt_templates" / "data_generation", personas, chat_model
        )
        return ResumableCsvJob(task, self._config.concurrency)

    def build_run_record(self, files: JobFiles, config_file: Path) -> RunRecord:
        return RunRecord(
            command=COMMAND_NAME,
            started_at=self._clock.now(),
            source_revision=GitRepository(self._repository_root).read_revision(),
            settings={
                "config_file": str(config_file),
                "input": str(files.input_path),
                "output": str(files.output_path),
                **self._config.model_dump(mode="json"),
            },
        )
