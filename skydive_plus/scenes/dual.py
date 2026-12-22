"""Tasks that need two arms: hand a bar over in the air, lift a long bar together.

They work with any robot whose arms are called ``left`` (on the +y side) and ``right``.
"""
from __future__ import annotations

import numpy as np

from ..core.registry import register
from .base import Scene
from .tabletop import COLORS, table_world

ARMS = ("left", "right")


class _BarScene(Scene):
    """One square bar on the table. Its long axis is x in its own frame; the +x end is blue
    (the left arm's end), the -x end red."""

    half_length = 0.12
    half = 0.0125             # of the square cross-section
    mass = 0.05
    grip = 0.075              # where each arm holds the bar, from its centre

    def __init__(self, x_range, y_range, yaw_range_deg, task: str):
        self.xr, self.yr, self.yaw_range = x_range, y_range, np.radians(yaw_range_deg)
        self.task = task

    def mjcf(self) -> str:
        h, end = self.half, self.half_length / 4
        parts = "".join(
            f'<geom type="box" pos="{x} 0 0" size="{length} {h} {h}" rgba="{COLORS[c]}" mass="{self.mass * share}" '
            f'friction="1.5 0.01 0.001" condim="4"/>'
            for x, length, c, share in ((0, 2 * end, "yellow", 0.5), (3 * end, end, "blue", 0.25),
                                        (-3 * end, end, "red", 0.25)))
        # without noslip iterations a bar held at one end slowly turns in the gripper
        return table_world(self._extra_xml() + f'<body name="bar" pos="0.5 0 {h}"><freejoint/>{parts}</body>',
                           option='noslip_iterations="5"')

    def _extra_xml(self) -> str:
        return ""

    def reset(self, sim, rng) -> None:
        missing = [a for a in ARMS if a not in sim.arms]
        if missing:
            raise ValueError(f"this scene needs a robot with a left and a right arm, e.g. arm=aloha (missing: {missing})")
        yaw = rng.uniform(*self.yaw_range)
        sim.set_free_body_pose("bar", [rng.uniform(*self.xr), rng.uniform(*self.yr), self.half],
                               [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def _held_by(self, sim, arm: str) -> bool:
        return sim.arms[arm].touches("bar")

    def privileged(self, sim) -> dict:
        return {"bar_pos": sim.body_pos("bar").round(4).tolist(),
                "bar_quat": sim.data.body("bar").xquat.round(4).tolist(), "plan": self.plan(sim)}

    def plan(self, sim) -> list[dict]:
        return []


@register("scene", "dual_handover")
class DualHandover(_BarScene):
    """The left arm picks the bar up, the right arm takes it over in the air and puts it into
    the zone on its own side. Neither arm can reach both places."""

    def __init__(self, x_range=(0.46, 0.54), y_range=(0.18, 0.26), yaw_range_deg=(-15, 15),
                 zone_y_range=(-0.26, -0.18), task: str | None = None):
        super().__init__(x_range, y_range, yaw_range_deg, task or
                         "Pick up the bar with the left arm, hand it over to the right arm in the air, and "
                         "put it down with the right arm in the green zone.")
        self.zone_yr = zone_y_range
        self.zone = np.array([0.5, -0.2])
        self.handed = False

    def _extra_xml(self):
        r, g, b, _ = COLORS["green"].split()
        return (f'<body name="zone" pos="0.5 -0.2 0.0005"><geom type="box" size="0.15 0.05 0.0005" '
                f'rgba="{r} {g} {b} 0.4" contype="0" conaffinity="0"/></body>')

    def reset(self, sim, rng):
        super().reset(sim, rng)
        self.zone = np.array([rng.uniform(*self.xr), rng.uniform(*self.zone_yr)])
        sim.model.body_pos[sim.model.body("zone").id][:2] = self.zone
        self.handed = False

    def update(self, sim):
        if not self.handed and sim.body_pos("bar")[2] > self.half + 0.03:
            self.handed = all(self._held_by(sim, a) for a in ARMS)

    def success(self, sim) -> bool:
        p = sim.body_pos("bar")
        return bool(self.handed and np.all(np.abs(p[:2] - self.zone) < 0.04) and abs(p[2] - self.half) < 0.006
                    and not any(self._held_by(sim, a) for a in ARMS))

    def describe(self) -> str:
        return ("A table with one square bar, 24 cm long and 2.5 cm thick, lying on the left side, and a green "
                "zone (30 x 10 cm) on the right side. The bar's blue end is for the left gripper and its red end "
                "for the right one, so that both have room to hold it at the same time. Turn a gripper by +90 "
                "degrees from its start pose to grasp across the bar with its camera pointing away from the "
                "other gripper.")

    def plan(self, sim):
        z = self.zone
        left, right = {"on": "bar", "along": self.grip, "turn": 180}, {"on": "bar", "along": -self.grip, "turn": 0}
        return [
            {"left": {**left, "up": 0.08, "gripper": "open"}},
            {"left": {**left, "up": 0.0}},
            {"left": {"gripper": "close"}},
            {"left": {"by": [0, 0, 0.12]}},
            {"left": {"bring": "bar", "to": [0.5, 0.0, 0.16], "yaw": 180},
             "right": {"to": [0.425, -0.16, 0.26], "yaw": 0, "gripper": "open"}},
            {"right": {**right, "up": 0.08}},
            {"right": {**right, "up": 0.0}},
            {"right": {"gripper": "close"}},
            {"left": {"gripper": "open"}},
            {"left": {"by": [0, 0, 0.08]}},
            {"left": {"by": [0, 0.15, 0]}, "right": {"bring": "bar", "to": [z[0], z[1], 0.10], "yaw": 0}},
            {"right": {"bring": "bar", "to": [z[0], z[1], self.half + 0.003]}},
            {"right": {"gripper": "open"}},
            {"right": {"by": [0, 0, 0.08]}},
        ]


@register("scene", "dual_lift")
class DualLift(_BarScene):
    """Both arms lift a long bar together and keep it level."""

    half_length = 0.24
    mass = 0.3
    grip = 0.18

    def __init__(self, x_range=(0.46, 0.54), y_range=(-0.03, 0.03), yaw_range_deg=(82, 98),
                 lift_height: float = 0.10, max_tilt_deg: float = 10.0, task: str | None = None):
        super().__init__(x_range, y_range, yaw_range_deg, task or
                         "Lift the long bar with both arms at the same time, about 15 cm off the table, and keep it level.")
        self.lift, self.max_tilt = lift_height, max_tilt_deg

    def success(self, sim) -> bool:
        w, x, y, z = sim.data.body("bar").xquat
        tilt = np.degrees(np.arcsin(np.clip(abs(2 * (x * z - w * y)), 0, 1)))      # of the long axis
        return bool(sim.body_pos("bar")[2] > self.half + self.lift and tilt < self.max_tilt
                    and all(self._held_by(sim, a) for a in ARMS))

    def describe(self) -> str:
        return ("A table with one square bar, 48 cm long and 2.5 cm thick, lying between the two arms. Its blue end "
                "is on the left arm's side, its red end on the right arm's side.")

    def plan(self, sim):
        left, right = {"on": "bar", "along": self.grip, "turn": 0}, {"on": "bar", "along": -self.grip, "turn": 180}
        return [
            {"left": {**left, "up": 0.08, "gripper": "open"}, "right": {**right, "up": 0.08, "gripper": "open"}},
            {"left": {**left, "up": 0.0}, "right": {**right, "up": 0.0}},
            {"left": {"gripper": "close"}, "right": {"gripper": "close"}},
            {"left": {"by": [0, 0, 0.15]}, "right": {"by": [0, 0, 0.15]}},
        ]
