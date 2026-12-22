from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Perception(ABC):
    """Produces the images the model sees. Sim cameras today; a real camera, or a real
    camera feeding a sim reconstruction, are drop-in replacements."""

    @abstractmethod
    def capture(self, sim) -> dict[str, np.ndarray]: ...

    @property
    def names(self) -> list[str]:
        """Feeds that do not come from the simulator (e.g. a real camera)."""
        return []

    def latest(self, name: str) -> np.ndarray | None:
        """Newest frame of one of ``names``, for the live view; None if there is none."""
        return None

    def close(self) -> None:
        pass
