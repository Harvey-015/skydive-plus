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
    # box the tool can usefully reach; the workspace safety layer stays inside it
    reach_low: list[float] | None = None
    reach_high: list[float] | None = None

    @property
    def path(self):
        return asset_path(self.mjcf)

    @property
    def placement(self) -> str:
        """Where the robot stands, for the prompt."""
        x, y, z = self.base_pos
        where = "the origin on the table" if not any(self.base_pos) else f"({x:g}, {y:g}, {z:g}) m"
        return f"The robot base is at {where}."


def fill_arm_name(value, name: str):
    """Replace ``{arm}`` in every string of a config value by the arm's name."""
    if isinstance(value, str):
        return value.replace("{arm}", name)
    if isinstance(value, list):
        return [fill_arm_name(v, name) for v in value]
    if isinstance(value, dict):
        return {fill_arm_name(k, name): fill_arm_name(v, name) for k, v in value.items()}
    return value


class MultiArm:
    """Several arms that work as one robot, e.g. a left and a right one (``type: multi``).

    ``common`` holds the fields every arm shares and ``arms`` what differs per arm (at least
    the base pose, unless it is part of the model file); ``{arm}`` in a string becomes the
    arm's name. The arm names are also the words models and the UI use to address an arm.
    """

    def __init__(self, arms: dict[str, dict | None], common: dict | None = None,
                 description: str = "", placement: str = ""):
        if len(arms) < 2:
            raise ValueError("type: multi needs at least two arms")
        self.arms = {n: Arm(**fill_arm_name({**(common or {}), **(own or {})}, n))
                     for n, own in arms.items()}
        self.description = description
        self.placement = placement or " ".join(
            f"The {n} arm's base is at ({', '.join(f'{v:g}' for v in a.base_pos)}) m."
            for n, a in self.arms.items())
