from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.types import Goal


class Safety(ABC):
    """Filters every goal before execution. Returns the (possibly clipped) goal and notes
    that are fed back to the model so it learns where the limits are."""

    @abstractmethod
    def filter(self, goal: Goal, ref: dict, sim) -> tuple[Goal | None, list[str]]: ...
