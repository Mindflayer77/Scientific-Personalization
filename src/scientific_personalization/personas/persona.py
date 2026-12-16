from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    persona_id: str
    display_name: str
    core_philosophy: str
    areas_of_expertise: list[str]
    what_i_look_for: list[str]
    what_i_reject: list[str]
    communication_style: str
    hypothesis_signature: list[str]
    vocabulary_markers: list[str]
