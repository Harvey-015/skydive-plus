from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from ..core.types import Goal


class ParseError(ValueError):
    pass


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply (tolerates ``` fences / prose)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            depth += ch == "{"
            depth -= ch == "}"
            if depth == 0:
                candidates.append(text[start:i + 1])
                break
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ParseError("no JSON object found in model output")


class ActionSpace(ABC):
    """How a model expresses motion: the format it is told to write, and how that text
    becomes controller goals."""

    @abstractmethod
    def instructions(self) -> str:
        """Format description inserted into the prompt."""

    @abstractmethod
    def parse(self, text: str, ref: dict[str, Any]) -> tuple[list[Goal], bool, str]:
        """-> (goals, done, thought). ``ref`` is the currently commanded target."""

    def json_schema(self) -> dict | None:
        return None
