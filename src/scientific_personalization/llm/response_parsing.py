import json
import re
from typing import Any

MARKDOWN_FENCE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.MULTILINE)


class JsonAnswerParser:
    """Reads a JSON object from a model answer; anything else reads as an empty object."""

    def parse_object(self, answer: str) -> dict[str, Any]:
        text = answer.strip()
        fenced = MARKDOWN_FENCE.match(text)
        if fenced:
            text = fenced.group(1).strip()
        try:
            parsed = json.loads(text)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
