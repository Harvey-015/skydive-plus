from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Recorder(ABC):
    """Stores what happened. Swap for LeRobot datasets, W&B, ROS bags..."""

    def start(self, config: dict, meta: dict) -> None: ...

    def wants_frame(self, t: float) -> str | None:
        """Camera name to render for the episode video at sim time ``t``, or None."""
        return None

    def frame(self, t: float, images: dict[str, np.ndarray]) -> None: ...

    def decision(self, record: dict[str, Any], images: dict[str, np.ndarray]) -> None: ...

    @abstractmethod
    def finish(self, summary: dict[str, Any]) -> str | None:
        """-> where the episode was written (if anywhere)."""
