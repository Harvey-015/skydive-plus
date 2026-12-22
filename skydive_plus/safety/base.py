from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.types import Goal, MultiGoal


class Safety(ABC):
    """Filters every goal before execution. Returns the (possibly clipped) goal and notes
    that are fed back to the model so it learns where the limits are."""

    @abstractmethod
    def filter(self, goal: Goal, ref: dict, sim) -> tuple[Goal | None, list[str]]:
        """For one arm; ``sim`` is that arm (see SimBackend.arms)."""

    def filter_all(self, goal: Goal, ref: dict, sim) -> tuple[Goal | None, list[str]]:
        """Filter a goal of the whole robot: arm by arm if it has several."""
        if not isinstance(goal, MultiGoal):
            return self.filter(goal, ref, sim)
        kept, notes = {}, []
        for name, g in goal.goals.items():
            g, n = self.filter(g, ref[name], sim.arms[name])
            notes += [f"{name}: {t}" for t in n]
            if g is not None:
                kept[name] = g
        goal.goals = kept
        return (goal if kept else None), notes

    def reset(self) -> None:
        """A new episode starts."""

    def guard(self, sim) -> str | None:
        """Called before every control step. A text means: stop all motion now, and why."""
        return None
