import pytest

from scientific_personalization.personas.persona import Persona
from scientific_personalization.personas.registry import PersonaRegistry

pytestmark = pytest.mark.unit


def _build_persona(persona_id: str) -> Persona:
    return Persona(
        persona_id=persona_id,
        display_name=f"{persona_id} name",
        core_philosophy=f"{persona_id} philosophy",
        areas_of_expertise=[],
        what_i_look_for=[],
        what_i_reject=[],
        communication_style=f"{persona_id} style",
        hypothesis_signature=[],
        vocabulary_markers=[],
    )


class TestLookingUpAPersona:
    def test_known_id_returns_its_persona(self):
        wanted = _build_persona("wanted")
        registry = PersonaRegistry([_build_persona("other"), wanted])

        assert registry.get("wanted") is wanted

    def test_unknown_id_raises(self):
        registry = PersonaRegistry([_build_persona("known")])

        with pytest.raises(KeyError):
            registry.get("unknown")


class TestListingPersonaIds:
    def test_ids_keep_the_given_order(self):
        persona_ids = ["second", "first", "third"]
        registry = PersonaRegistry(_build_persona(persona_id) for persona_id in persona_ids)

        assert registry.persona_ids == persona_ids
