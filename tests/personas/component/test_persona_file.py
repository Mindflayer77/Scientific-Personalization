import json

import pytest

from scientific_personalization.personas.registry import PersonaRegistry

pytestmark = pytest.mark.component


class TestLoadingThePersonaFile:
    def test_every_entry_becomes_a_persona(self, repository_root):
        personas_file = repository_root / "personas" / "personas_all.json"
        entries = json.loads(personas_file.read_text(encoding="utf-8"))

        registry = PersonaRegistry.load(personas_file)

        assert registry.persona_ids == [entry["persona_id"] for entry in entries]
