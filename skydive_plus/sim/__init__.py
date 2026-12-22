from .base import SimBackend
from ..core.registry import register as _register


@_register("sim", "mujoco")
def _mujoco(**kw):  # imported lazily so the rest of the platform works without MuJoCo
    from .mujoco_backend import MujocoBackend
    return MujocoBackend(**kw)


@_register("sim", "piper_real")
def _piper_real(**kw):  # the real PiPER (or its software stand-in), see piper_real.py
    from .piper_real import PiperReal
    return PiperReal(**kw)
