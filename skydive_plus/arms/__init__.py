from ..core.registry import register
from .base import Arm, MultiArm

# A generic MJCF arm: everything comes from YAML (see configs/arm/*.yaml).
register("arm", "mjcf")(Arm)
# Two or more arms that work as one robot (see configs/arm/aloha.yaml).
register("arm", "multi")(MultiArm)
