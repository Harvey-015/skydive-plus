from __future__ import annotations

from dataclasses import dataclass, field

from ..assets import asset_path


@dataclass
class Arm:
    """Describes an arm model; the sim backend turns it into physics.

    Any MJCF arm works if it has position actuators on its joints and a site where
    the end effector is mounted. Add a new arm with a YAML file only:
    ``type: mjcf`` plus the fields below.
    """
    mjcf: str
    root_body: str
    joints: list[str]
    actuators: list[str]
    home_q: list[float]
    attachment_site: str | None = None     # where a separate end effector is mounted
    flange_body: str | None = None         # last link (TCP parent if the gripper is built in)
    base_pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    base_quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    description: str = ""
    # False if the arm cannot hold the tool straight down in its working area (PiPER):
    # the Cartesian controller then keeps the tool tilt of the home pose.
    tool_down: bool = True
    # tuning for the Cartesian controller on this arm, e.g. {pos_gain: 0.3}; the
    # controller config still wins where it sets the same key
    controller_hints: dict = field(default_factory=dict)

    @property
    def path(self):
        return asset_path(self.mjcf)
