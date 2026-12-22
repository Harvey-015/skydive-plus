from ..core.registry import register
from .base import Arm

# A generic MJCF arm: everything comes from YAML (see configs/arm/*.yaml).
register("arm", "mjcf")(Arm)
