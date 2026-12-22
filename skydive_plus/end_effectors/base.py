from __future__ import annotations

from dataclasses import dataclass, field

from ..assets import asset_path


@dataclass
class EndEffector:
    """A tool mounted on the arm's attachment site (``mjcf`` set), or a gripper that is
    already part of the arm model (``mjcf: null``, actuators named as in the arm file).

    ``open_ctrl``/``close_ctrl`` map the normalized gripper command (0 open, 1 closed)
    to actuator controls. ``tcp_pos`` is the tool centre point in the root body frame.
    """
    mjcf: str | None
    root_body: str | None
    actuators: list[str] = field(default_factory=list)
    open_ctrl: list[float] = field(default_factory=list)
    close_ctrl: list[float] = field(default_factory=list)
    tcp_pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tcp_body: str | None = None        # for grippers built into the arm MJCF
    contact_bodies: list[str] = field(default_factory=list)   # used by touch/contact sensors
    description: str = ""

    @property
    def path(self):
        return asset_path(self.mjcf) if self.mjcf else None

    def ctrl_for(self, cmd: float) -> list[float]:
        cmd = min(max(cmd, 0.0), 1.0)
        return [o + (c - o) * cmd for o, c in zip(self.open_ctrl, self.close_ctrl)]
