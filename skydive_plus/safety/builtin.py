from __future__ import annotations

import numpy as np

from ..core.registry import register
from ..core.types import EEGoal, JointGoal
from .base import Safety


@register("safety", "none")
class NoSafety(Safety):
    def filter(self, goal, ref, sim):
        return goal, []


@register("safety", "workspace")
class Workspace(Safety):
    """Keeps the TCP inside a box, limits step size and speed, clamps joints."""

    def __init__(self, low=(0.15, -0.45, 0.005), high=(0.75, 0.45, 0.60),
                 max_step: float = 0.10, max_speed: float = 0.30,
                 min_duration: float = 0.05, max_duration: float = 3.0):
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)
        self.max_step, self.max_speed = max_step, max_speed
        self.min_d, self.max_d = min_duration, max_duration

    def filter(self, goal, ref, sim):
        notes = []
        goal.duration = float(np.clip(goal.duration, self.min_d, self.max_d))
        if isinstance(goal, EEGoal) and goal.pos is not None:
            start = np.asarray(ref["pos"], float)
            step = goal.pos - start
            n = np.linalg.norm(step)
            if n > self.max_step:
                goal.pos = start + step * (self.max_step / n)
                notes.append(f"step limited to {self.max_step * 100:.0f} cm")
            clipped = np.clip(goal.pos, self.low, self.high)
            if not np.allclose(clipped, goal.pos):
                notes.append("target clipped to workspace")
                goal.pos = clipped
            dist = np.linalg.norm(goal.pos - start)
            if dist / goal.duration > self.max_speed:
                goal.duration = dist / self.max_speed
        if isinstance(goal, JointGoal) and goal.q is not None:
            lo, hi = sim.arm_limits()
            goal.q = np.clip(goal.q, lo, hi)
        return goal, notes
