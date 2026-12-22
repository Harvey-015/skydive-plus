from __future__ import annotations

from ..core.registry import register
from .base import Perception


@register("perception", "sim_camera")
class SimCamera(Perception):
    def __init__(self, cameras: list[str] = ("front",), width: int = 320, height: int = 240):
        self.cameras = list(cameras)
        self.width, self.height = width, height

    def capture(self, sim):
        return {c: sim.render(c, self.width, self.height) for c in sim.expand_cameras(self.cameras)}
