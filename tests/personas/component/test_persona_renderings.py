import json

import pytest

from scientific_personalization.personas.describer import PersonaDescriber
from scientific_personalization.personas.registry import PersonaRegistry

pytestmark = pytest.mark.component

DESCRIBER_BUILDER_BY_RENDERING = {
    "generation_and_judging": PersonaDescriber.for_generation,
    "rationale_simulation": PersonaDescriber.for_rationale_simulation,
    "training_and_inference": PersonaDescriber.for_training,
}


@pytest.fixture(scope="module")
def recorded_renderings(characterization_root):
    fixture_file = characterization_root / "personas" / "renderings.json"
    return json.loads(fixture_file.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def registry(repository_root, recorded_renderings):
    return PersonaRegistry.load(repository_root / recorded_renderings["personas_file"])


class TestRenderingEveryPersonaForEachPipelineStep:
    @pytest.mark.parametrize("rendering", DESCRIBER_BUILDER_BY_RENDERING)
    def test_description_equals_the_recorded_text(
        self, rendering, repository_root, registry, recorded_renderings
    ):
        templates_root = repository_root / "prompt_templates" / "data_generation"
        describer = DESCRIBER_BUILDER_BY_RENDERING[rendering](templates_root)
        text_by_persona_id = {
            persona_id: renderings[rendering]
            for persona_id, renderings in recorded_renderings["renderings"].items()
        }

        description_by_persona_id = {
            persona_id: describer.describe(registry.get(persona_id))
            for persona_id in text_by_persona_id
        }

        assert description_by_persona_id == text_by_persona_id
