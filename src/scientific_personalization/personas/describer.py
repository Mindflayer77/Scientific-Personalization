from collections.abc import Callable
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, Template

from scientific_personalization.personas.persona import Persona

PERSONA_TEMPLATE_NAME = "persona_template_2.j2"

ListFormat = Callable[[list[str]], str | list[str]]


class PersonaDescriber:
    def __init__(self, template: Template, format_list: ListFormat):
        self._template = template
        self._format_list = format_list

    @classmethod
    def for_generation(cls, templates_root: Path) -> "PersonaDescriber":
        environment = Environment(
            loader=FileSystemLoader(templates_root), keep_trailing_newline=True
        )
        return cls(environment.get_template(PERSONA_TEMPLATE_NAME), ", ".join)

    @classmethod
    def for_rationale_simulation(cls, templates_root: Path) -> "PersonaDescriber":
        environment = Environment(loader=FileSystemLoader(templates_root))
        return cls(environment.get_template(PERSONA_TEMPLATE_NAME), ", ".join)

    @classmethod
    def for_training(cls, templates_root: Path) -> "PersonaDescriber":
        environment = Environment(
            loader=FileSystemLoader(templates_root), keep_trailing_newline=True
        )
        return cls(environment.get_template(PERSONA_TEMPLATE_NAME), list)

    def describe(self, persona: Persona) -> str:
        return self._template.render(
            display_name=persona.display_name,
            core_philosophy=persona.core_philosophy,
            areas_of_expertise=self._format_list(persona.areas_of_expertise),
            communication_style=persona.communication_style,
            what_i_look_for=self._format_list(persona.what_i_look_for),
            what_i_reject=self._format_list(persona.what_i_reject),
            hypothesis_signature=self._format_list(persona.hypothesis_signature),
            vocabulary_markers=self._format_list(persona.vocabulary_markers),
        )
