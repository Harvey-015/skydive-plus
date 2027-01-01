from __future__ import annotations

import numpy as np

from ..core.registry import register
from ..core.types import JointGoal
from .base import Controller


@register("controller", "joint_position")
class JointPosition(Controller):
    """Linear interpolation of joint targets. Pair with the `joint_delta` action space."""

    goal_type = JointGoal

    def __init__(self, interpolate: bool = True):
        self.interpolate = interpolate

    def reset(self, sim):
        self.q = sim.arm_targets()
        self._start = self.q.copy()
        self._goal = None
        self._t = 0.0

    def set_goal(self, goal, sim):
        if not isinstance(goal, JointGoal):
            raise TypeError("joint_position needs JointGoal")
        self._start, self._goal, self._t = self.q.copy(), goal, 0.0
        if goal.gripper is not None:
            sim.set_gripper(goal.gripper)

    def hold(self, sim):
        self.set_goal(JointGoal(q=self.q.copy(), duration=0.0), sim)

    def busy(self):
        return self._goal is not None and self._t < self._goal.duration

    def update(self, sim, dt):
        if self._goal is not None and self._goal.q is not None:
            self._t += dt
            a = min(1.0, self._t / max(self._goal.duration, 1e-6)) if self.interpolate else 1.0
            self.q = self._start + a * (np.asarray(self._goal.q) - self._start)
        sim.set_arm_targets(self.q)

    def reference(self, sim):
        p, _ = sim.tcp_pose()
        return {"q": self.q.copy(), "pos": p, "yaw": 0.0, "gripper": sim.gripper_cmd()}
