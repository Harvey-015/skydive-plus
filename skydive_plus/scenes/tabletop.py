from __future__ import annotations

import numpy as np

from ..core.registry import register
from .base import Scene

COLORS = {
    "red": "0.85 0.15 0.15 1", "green": "0.2 0.7 0.25 1", "blue": "0.2 0.35 0.85 1",
    "yellow": "0.9 0.8 0.15 1", "purple": "0.55 0.25 0.7 1",
}


def table_world(bodies: str, option: str = "") -> str:
    """The table with its light and cameras, plus the given bodies; ``option`` holds attributes
    of MuJoCo's <option> element."""
    return f"""
<mujoco model="tabletop">
  <option {option}/>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="1280" offheight="960"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.7 0.8" rgb2="0.2 0.25 0.3" width="256" height="1536"/>
    <texture type="2d" name="wood" builtin="flat" rgb1="0.72 0.6 0.45" width="64" height="64"/>
    <material name="table" texture="wood" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0.3 0 1.8" dir="0 0 -1" directional="true"/>
    <geom name="table" type="plane" size="1.2 1.2 0.05" material="table"/>
    <camera name="front" pos="1.45 0 0.95" xyaxes="0 1 0 -0.55 0 0.83" fovy="50"/>
    <camera name="side" pos="0.5 -0.95 0.55" xyaxes="1 0 0 0 0.5 0.87" fovy="55"/>
    <camera name="top" pos="0.5 0 1.3" xyaxes="0 -1 0 1 0 0" fovy="45"/>
    {bodies}
  </worldbody>
</mujoco>"""


@register("scene", "tabletop_pick")
class TabletopPick(Scene):
    """Coloured cubes on a table; pick up the target cube and lift it."""

    def __init__(self, target: str = "red", distractors: list[str] | None = None,
                 cube_size: float = 0.02, lift_height: float = 0.10,
                 x_range=(0.40, 0.60), y_range=(-0.18, 0.18), min_spacing: float = 0.08,
                 task: str | None = None):
        self.target = target
        self.distractors = list(distractors if distractors is not None else ["blue", "green"])
        self.half = cube_size
        self.lift = lift_height
        self.xr, self.yr = x_range, y_range
        self.spacing = min_spacing
        self.task = task or f"Pick up the {target} cube and lift it about 15 cm off the table."
        self.cubes = [target] + [d for d in self.distractors if d != target]

    def mjcf(self) -> str:
        h = self.half
        cubes = "\n".join(
            f'<body name="{c}_cube" pos="0.5 {i * 0.1} {h}"><freejoint/>'
            f'<geom type="box" size="{h} {h} {h}" rgba="{COLORS.get(c, "0.6 0.6 0.6 1")}" '
            f'mass="0.05" friction="1.5 0.01 0.001" condim="4"/></body>'
            for i, c in enumerate(self.cubes))
        return table_world(self._extra_xml() + cubes)

    def _extra_xml(self) -> str:
        """More world bodies (zones, plates) for task variants."""
        return ""

    def reset(self, sim, rng) -> None:
        placed: list[np.ndarray] = []
        for c in self.cubes:
            for _ in range(100):
                p = np.array([rng.uniform(*self.xr), rng.uniform(*self.yr)])
                if all(np.linalg.norm(p - q) > self.spacing for q in placed):
                    break
            placed.append(p)
            yaw = rng.uniform(-np.pi / 4, np.pi / 4)
            sim.set_free_body_pose(f"{c}_cube", [p[0], p[1], self.half],
                                   [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def _target_pos(self, sim):
        return sim.body_pos(f"{self.target}_cube")

    def success(self, sim) -> bool:
        return bool(self._target_pos(sim)[2] > self.half + self.lift)

    def privileged(self, sim) -> dict:
        out = {f"{c}_cube_pos": sim.body_pos(f"{c}_cube").round(4).tolist() for c in self.cubes}
        out.update({f"{c}_cube_quat": sim.data.body(f"{c}_cube").xquat.round(4).tolist()
                    for c in self.cubes})
        out["target"] = f"{self.target}_cube"
        out["target_quat"] = out[f"{self.target}_cube_quat"]
        return out

    def describe(self) -> str:
        return (f"A table with {len(self.cubes)} small cubes ({', '.join(self.cubes)}), "
                f"each {self.half * 200:.0f} cm wide.")
