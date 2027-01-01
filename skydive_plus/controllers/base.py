from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..core.types import Goal


class Controller(ABC):
    """Turns goals into actuator commands at the control rate (e.g. 100 Hz)."""

    goal_type: type = Goal     # the kind of goal set_goal takes

    @abstractmethod
    def reset(self, sim) -> None: ...

    @abstractmethod
    def set_goal(self, goal: Goal, sim) -> None: ...

    @abstractmethod
    def update(self, sim, dt: float) -> None: ...

    @abstractmethod
    def reference(self, sim) -> dict[str, Any]:
        """Currently commanded target; action spaces apply deltas to this."""

    def hold(self, sim) -> None:
        """Give up the current goal and stay at the target commanded right now."""

    def busy(self) -> bool:
        """True while the current goal's duration has not elapsed."""
        return False
