from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..arms.base import fill_arm_name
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
    # tool frame: z points out of the gripper, the fingers open along y
    tcp_quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    tcp_body: str | None = None        # for grippers built into the arm MJCF
    camera: str | None = None          # wrist camera in the model file; null = add a generic one
    contact_bodies: list[str] = field(default_factory=list)   # used by touch/contact sensors
    # finger joints at the start of an episode, for models whose zero position is closed
    open_q: dict[str, float] = field(default_factory=dict)
    description: str = ""

    @property
    def path(self):
        return asset_path(self.mjcf) if self.mjcf else None

    def for_arm(self, name: str) -> "EndEffector":
        """The same tool on one arm of a multi-arm robot (``{arm}`` in names is filled in)."""
        return EndEffector(**fill_arm_name(asdict(self), name))

    def ctrl_for(self, cmd: float) -> list[float]:
        cmd = min(max(cmd, 0.0), 1.0)
        return [o + (c - o) * cmd for o, c in zip(self.open_ctrl, self.close_ctrl)]
