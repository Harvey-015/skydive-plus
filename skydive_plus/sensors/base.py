from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Sensor(ABC):
    """Adds named readings to Observation.sensors. Touch, force/torque, audio... later."""
    name: str = "sensor"

    @abstractmethod
    def read(self, sim) -> dict[str, Any]: ...
