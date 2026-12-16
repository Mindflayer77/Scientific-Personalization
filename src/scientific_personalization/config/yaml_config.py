from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict


class YamlConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        with path.open(encoding="utf-8") as file:
            return cls.model_validate(yaml.safe_load(file))
