from __future__ import annotations

from ..core.types import MultiGoal
from .base import Controller


class MultiArmController(Controller):
    """Runs one ordinary controller per arm, all in the same control step."""

    def __init__(self, controllers: dict[str, Controller]):
        self.controllers = controllers

    def reset(self, sim):
        for name, c in self.controllers.items():
            c.reset(sim.arms[name])

    def set_goal(self, goal, sim):
        if not isinstance(goal, MultiGoal):
            raise TypeError("a robot with several arms needs MultiGoal")
        for name, g in goal.goals.items():
            self.controllers[name].set_goal(g, sim.arms[name])

    def update(self, sim, dt):
        for name, c in self.controllers.items():
            c.update(sim.arms[name], dt)

    def reference(self, sim):
        return {name: c.reference(sim.arms[name]) for name, c in self.controllers.items()}

    def hold(self, sim):
        for name, c in self.controllers.items():
            c.hold(sim.arms[name])

    def busy(self):
        return any(c.busy() for c in self.controllers.values())
