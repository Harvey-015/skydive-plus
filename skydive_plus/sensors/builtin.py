from __future__ import annotations

import numpy as np

from ..core.registry import register
from .base import Sensor


@register("sensor", "joint_state")
class JointState(Sensor):
    name = "joint_state"

    def read(self, sim):
        return {"joint_pos": sim.arm_q().round(4).tolist()}


@register("sensor", "finger_contact")
class FingerContact(Sensor):
    """Normal force on the gripper fingers: a first, crude stand-in for touch.
    Reports the total, one value per finger (an uneven pair means the object is held
    off-centre or slipping) and whether anything is touched."""
    name = "finger_contact"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def read(self, sim):
        bodies = sim.ee.contact_bodies
        if not bodies:
            return {}
        per = [float(sim.contact_force([b])) for b in bodies]
        f = sum(per)
        return {"finger_force_N": round(f, 2), "finger_forces_N": [round(v, 2) for v in per],
                "touching": bool(f > self.threshold)}
