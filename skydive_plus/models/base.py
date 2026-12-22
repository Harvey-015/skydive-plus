from __future__ import annotations

import base64
import io
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..core.types import Observation
from ..prompts.base import Prompt


def jpeg_b64(img: np.ndarray, quality: int = 80) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Model(ABC):
    """The brain. Gets the prompt (with frames) and returns raw text in the action-space
    format. Anything that can do that plugs in: cloud LLMs, a local VLM, a VLA policy,
    a scripted baseline, or a human typing in the Web UI."""

    def reset(self) -> None:
        pass

    @abstractmethod
    def act(self, prompt: Prompt, obs: Observation) -> tuple[str, dict[str, Any]]:
        """-> (reply text, usage/metadata)"""
