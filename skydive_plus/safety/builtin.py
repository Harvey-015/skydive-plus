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
    """Keeps the TCP inside a box, limits step size and speed, clamps joints.

    Robots with several arms are also stopped when two arms come closer than
    ``arm_clearance`` metres; moving apart again is always allowed."""

    def __init__(self, low=(0.15, -0.45, 0.005), high=(0.75, 0.45, 0.60),
                 max_step: float = 0.10, max_speed: float = 0.30,
                 min_duration: float = 0.05, max_duration: float = 3.0, arm_clearance: float = 0.02):
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)
        self.max_step, self.max_speed = max_step, max_speed
        self.min_d, self.max_d = min_duration, max_duration
        self.clearance = arm_clearance
        self.reset()

    def reset(self):
        self._gap: float | None = None

    def guard(self, sim):
        if not sim.multi_arm or self.clearance <= 0:
            return None
        gap = sim.arm_distance(self.clearance + 0.10)
        closing = 0.0 if self._gap is None else self._gap - gap        # per control step
        self._gap = gap
        # look ahead 10 steps: the arms need some way to stop
        if closing > 1e-5 and gap - 10 * closing < self.clearance:
            return "the arms came too close to each other and were stopped; move them apart"
        return None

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
            arm = getattr(sim, "arm", None)
            low, high = self.low, self.high
            if getattr(arm, "reach_low", None):
                low = np.maximum(low, arm.reach_low)
            if getattr(arm, "reach_high", None):
                high = np.minimum(high, arm.reach_high)
            clipped = np.clip(goal.pos, low, high)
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
