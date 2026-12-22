from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Turn:
    role: str                                  # "user" | "assistant"
    text: str
    images: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Prompt:
    """Provider-neutral prompt; each model adapter converts it to its own API format."""
    system: str
    turns: list[Turn]
