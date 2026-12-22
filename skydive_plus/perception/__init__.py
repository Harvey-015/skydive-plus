from .base import Perception
from . import sim_camera  # noqa: F401
from ..core.registry import register as _register


@_register("perception", "webcam")
def _webcam(**kw):  # imported lazily so OpenCV is only needed when used
    from .webcam import Webcam
    return Webcam(**kw)
