from dataclasses import dataclass

from jinja2 import Environment, Template


@dataclass(frozen=True)
class ChatPromptTemplates:
    system: Template
    user: Template

    @classmethod
    def load(
        cls, environment: Environment, system_name: str, user_name: str
    ) -> "ChatPromptTemplates":
        return cls(environment.get_template(system_name), environment.get_template(user_name))
