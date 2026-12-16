import pytest
from jinja2 import Environment

from scientific_personalization.personas.describer import PersonaDescriber
from scientific_personalization.personas.persona import Persona

pytestmark = pytest.mark.unit

EXPERTISE = ["first area", "second area"]

PERSONA = Persona(
    persona_id="persona",
    display_name="Display name",
    core_philosophy="Philosophy",
    areas_of_expertise=EXPERTISE,
    what_i_look_for=["looked for"],
    what_i_reject=["rejected"],
    communication_style="Style",
    hypothesis_signature=["signature"],
    vocabulary_markers=["marker"],
)


def _render_expertise(format_list) -> str:
    template = Environment().from_string("{{ areas_of_expertise }}")
    return PersonaDescriber(template, format_list).describe(PERSONA)


class TestDescribingWithCommaJoinedLists:
    def test_list_items_are_joined_with_a_comma(self):
        assert _render_expertise(", ".join) == ", ".join(EXPERTISE)


class TestDescribingWithListsAsPythonLists:
    def test_list_is_written_as_its_python_repr(self):
        assert _render_expertise(list) == repr(EXPERTISE)


class TestDescribingScalarFields:
    def test_scalar_fields_are_rendered_unchanged(self):
        template = Environment().from_string(
            "{{ display_name }}|{{ core_philosophy }}|{{ communication_style }}"
        )

        description = PersonaDescriber(template, list).describe(PERSONA)

        assert description == "|".join(
            [PERSONA.display_name, PERSONA.core_philosophy, PERSONA.communication_style]
        )
