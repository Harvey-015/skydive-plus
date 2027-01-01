from __future__ import annotations

import math

import numpy as np

from ..core.registry import register
from ..core.types import EEGoal
from .base import Controller


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def orientation_error(R, Rd):
    return 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))


@register("controller", "diff_ik")
class DiffIK(Controller):
    """Damped-least-squares differential IK on the TCP, tool kept pointing down
    (or, for arms whose config says ``tool_down: false``, kept at the home tilt).
    Yaw turns the tool about its own axis.

    The commanded pose moves linearly to each goal over the goal's duration
    (``interpolate: false`` = pass-through: jump straight to the model's target); each tick
    the joint targets are nudged so the measured TCP follows it. Works for any arm the
    sim backend exposes a Jacobian for.

    ``servo_delay`` (seconds, one value per joint) is for arms whose joints follow their
    targets with a clear delay. Correcting the measured error at every tick would then
    overshoot and oscillate, so the pose the joints are already heading for is corrected
    instead, and moving joints get targets that far ahead in time. Once the arm has come to
    rest, the remaining error (it sags under its own weight) is taken out slowly at
    ``settle_gain`` per second."""

    goal_type = EEGoal
    DEFAULTS = dict(damping=0.05, pos_gain=0.6, rot_gain=0.6, max_dq=0.05, nullspace_gain=0.02,
                    max_lead=0.15, servo_delay=None, settle_gain=4.0)

    def __init__(self, tool_down: bool = True, interpolate: bool = True, **gains):
        unknown = set(gains) - set(self.DEFAULTS)
        if unknown:
            raise TypeError(f"diff_ik: unknown parameters {sorted(unknown)}")
        self.interpolate = interpolate
        self.tool_down = tool_down
        self._explicit = dict(gains)       # set in the controller config: always wins
        self._apply_gains({})

    def _apply_gains(self, hints: dict) -> None:
        g = {**self.DEFAULTS, **{k: v for k, v in hints.items() if k in self.DEFAULTS},
             **self._explicit}
        self.damping, self.kp, self.kr = g["damping"], g["pos_gain"], g["rot_gain"]
        self.max_dq, self.kn, self.max_lead = g["max_dq"], g["nullspace_gain"], g["max_lead"]
        self.servo_delay = None if g["servo_delay"] is None else np.asarray(g["servo_delay"], float)
        self.settle_gain = g["settle_gain"]

    def reset(self, sim):
        p, R = sim.tcp_pose()
        arm = getattr(sim, "arm", None)
        # per-arm tuning from the arm config (e.g. PiPER's weak wrist servos)
        self._apply_gains(getattr(arm, "controller_hints", None) or {})
        if self.tool_down and getattr(arm, "tool_down", True):
            x = R[:, 0].copy()
            x[2] = 0
            x = x / (np.linalg.norm(x) + 1e-9) if np.linalg.norm(x) > 1e-3 else np.array([1.0, 0, 0])
            z = np.array([0, 0, -1.0])
            R = np.column_stack([x, np.cross(z, x), z])
        self.R0 = R
        self.q_home = sim.arm_q()
        self.q_cmd = sim.arm_targets()
        self.pos, self.yaw = p.copy(), 0.0
        self._start = (self.pos.copy(), self.yaw)
        self._goal = None
        self._t = 0.0
        self._settle = np.zeros(6)
        self._last_p = p.copy()

    def set_goal(self, goal, sim):
        if not isinstance(goal, EEGoal):
            raise TypeError("diff_ik needs EEGoal (use an ee_* action space)")
        self._start = (self.pos.copy(), self.yaw)
        self._goal = goal
        self._t = 0.0
        if goal.gripper is not None:
            sim.set_gripper(goal.gripper)

    def hold(self, sim):
        self.set_goal(EEGoal(pos=self.pos.copy(), yaw=self.yaw, duration=0.0), sim)

    def busy(self):
        return self._goal is not None and self._t < self._goal.duration

    def update(self, sim, dt):
        if self._goal is not None:
            self._t += dt
            a = min(1.0, self._t / max(self._goal.duration, 1e-6)) if self.interpolate else 1.0
            p0, y0 = self._start
            gp = self._goal.pos if self._goal.pos is not None else p0
            gy = self._goal.yaw if self._goal.yaw is not None else y0
            self.pos = p0 + a * (np.asarray(gp) - p0)
            self.yaw = y0 + a * (gy - y0)
        p, R = sim.tcp_pose()
        # turn about the tool axis; for a tool pointing straight down (axis = -z) this is
        # the same as turning about the world z axis by +yaw
        Rd = self.R0 @ rotz(-self.yaw)
        err = np.concatenate([self.pos - p, orientation_error(R, Rd)])
        J = sim.tcp_jacobian()
        q = sim.arm_q()
        if self.servo_delay is not None:
            if not self.busy() and np.linalg.norm(p - self._last_p) < 0.02 * dt:
                limit = np.array([0.04] * 3 + [0.15] * 3)
                self._settle = np.clip(self._settle + self.settle_gain * dt * err, -limit, limit)
            self._last_p = p
            err = err + self._settle - J @ (self.q_cmd - q)
        err = err * np.repeat([self.kp, self.kr], 3)
        JJt = J @ J.T + (self.damping ** 2) * np.eye(6)
        Jpinv = J.T @ np.linalg.inv(JJt)
        dq = Jpinv @ err + (np.eye(len(q)) - Jpinv @ J) @ (self.kn * (self.q_home - q))
        dq = np.clip(dq, -self.max_dq, self.max_dq)
        lo, hi = sim.arm_limits()
        # integrate on the commanded joints (weak position servos, e.g. PiPER's wrist, lag
        # behind; stepping from the measured q would stall them), but never run far ahead
        base = np.clip(self.q_cmd, q - self.max_lead, q + self.max_lead)
        last, self.q_cmd = self.q_cmd, np.clip(base + dq, lo, hi)
        ahead = 0.0 if self.servo_delay is None else self.servo_delay * (self.q_cmd - last) / dt
        sim.set_arm_targets(self.q_cmd + ahead)

    def reference(self, sim):
        return {"pos": self.pos.copy(), "yaw": self.yaw, "gripper": sim.gripper_cmd(),
                "q": sim.arm_q()}
