import json
from collections.abc import Iterable
from pathlib import Path

from scientific_personalization.personas.persona import Persona


class PersonaRegistry:
    def __init__(self, personas: Iterable[Persona]):
        self._persona_by_id = {persona.persona_id: persona for persona in personas}

    @classmethod
    def load(cls, path: Path) -> "PersonaRegistry":
        with path.open(encoding="utf-8") as file:
            entries = json.load(file)
        return cls(Persona(**entry) for entry in entries)

    @property
    def persona_ids(self) -> list[str]:
        return list(self._persona_by_id)

    def get(self, persona_id: str) -> Persona:
        return self._persona_by_id[persona_id]
