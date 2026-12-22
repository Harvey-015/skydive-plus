from ..core.registry import register
from .base import EndEffector

# Generic: every gripper is described in YAML (configs/end_effector/*.yaml).
register("end_effector", "mjcf")(EndEffector)


@register("end_effector", "none")
class NoEndEffector(EndEffector):
    def __init__(self, tcp_pos=None, tcp_body=None, description="bare flange"):
        super().__init__(mjcf=None, root_body=None, tcp_pos=tcp_pos or [0, 0, 0],
                         tcp_body=tcp_body, description=description)
