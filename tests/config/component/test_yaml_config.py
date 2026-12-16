import pytest
from pydantic import ValidationError

from scientific_personalization.config.yaml_config import YamlConfig

pytestmark = pytest.mark.component


class InnerSection(YamlConfig):
    name: str


class OuterSection(YamlConfig):
    inner: InnerSection
    count: int


class TestLoadingAYamlFile:
    def test_nested_sections_are_read_into_their_types(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text("inner:\n  name: value\ncount: 3\n", encoding="utf-8")

        config = OuterSection.from_yaml(config_file)

        assert config == OuterSection(inner=InnerSection(name="value"), count=3)

    def test_an_unknown_key_is_rejected(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "inner:\n  name: value\n  misspelled: 1\ncount: 3\n", encoding="utf-8"
        )

        with pytest.raises(ValidationError):
            OuterSection.from_yaml(config_file)
