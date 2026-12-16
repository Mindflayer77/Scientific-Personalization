"""Generates the neutral research question for every preliminary hypothesis of a CSV.

Usage:
    python scripts/dataset_generation/generate_neutral_questions.py \\
        --input <preliminary hypotheses CSV> --output <questions CSV>

Paths are relative to the repository root. Requires the GEMINI_PROJECT_ID_2 environment variable.
A rerun resumes: rows already in the output are not generated again.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from scientific_personalization.clock import SystemClock
from scientific_personalization.dataset.generation.neutral_question import NeutralQuestionConfig
from scientific_personalization.dataset.generation.neutral_question_builder import (
    COMMAND_NAME,
    NeutralQuestionJobBuilder,
)
from scientific_personalization.jobs.resumable_csv_job import JobFiles
from scientific_personalization.jobs.run_manifest import RunManifest
from scientific_personalization.llm.gemini import PROJECT_ID_VARIABLE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "configs" / "dataset_generation" / "neutral_question.yaml"

logger = logging.getLogger(COMMAND_NAME)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_FILE)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()
    args = parse_args()
    files = JobFiles(PROJECT_ROOT / args.input, PROJECT_ROOT / args.output)
    builder = NeutralQuestionJobBuilder(
        NeutralQuestionConfig.from_yaml(args.config), SystemClock(), PROJECT_ROOT
    )
    manifest = RunManifest.beside(files.output_path)
    manifest.append(builder.build_run_record(files, args.config))

    chat_model = builder.build_chat_model(os.environ[PROJECT_ID_VARIABLE])
    outcome = builder.build_job(chat_model).run(files)

    usage = chat_model.total_usage
    logger.info(
        "Rows written %d, left out %d, failed %d. %d completions used %d prompt, "
        "%d candidate, %d thought, %d total tokens.",
        outcome.written_count,
        outcome.skipped_count,
        outcome.failed_count,
        chat_model.completion_count,
        usage.prompt_tokens,
        usage.candidates_tokens,
        usage.thoughts_tokens,
        usage.total_tokens,
    )
    logger.info("Output: %s. Run recorded in %s.", files.output_path, manifest.path)
    if outcome.failed_count:
        sys.exit(1)


if __name__ == "__main__":
    main()
