from __future__ import annotations

import math

import numpy as np

from ..core.registry import register
from ..core.types import JointGoal
from .base import ActionSpace, ParseError, extract_json
from .ee_delta import _gripper


@register("action_space", "joint_delta")
class JointDelta(ActionSpace):
    """Per-joint angle changes in degrees. Pair with controller `joint_position`."""

    def __init__(self, max_actions: int = 5, default_duration: float = 0.5):
        self.max_actions = max_actions
        self.default_duration = default_duration

    def instructions(self):
        return f"""Reply with ONE JSON object and nothing else:
{{"thought": "<what you see and why you move this way, one or two short sentences>", "actions": [{{"joints": [d1, d2, ...], "gripper": "open"|"close"|"keep", "duration": s}}], "done": false}}
- joints: change of every arm joint in degrees, same order as sensors.joint_pos (which is in radians); small steps (<10).
- Give 1-{self.max_actions} actions. "done": true only when the task is finished."""

    def parse(self, text, ref):
        obj = extract_json(text)
        q = np.asarray(ref["q"], float).copy()
        goals = []
        for a in (obj.get("actions") or [])[: self.max_actions]:
            d = np.asarray(a.get("joints", [0] * len(q)), float)
            if d.shape != q.shape:
                raise ParseError(f"'joints' needs {len(q)} numbers")
            q = q + np.radians(d)
            goals.append(JointGoal(q=q.copy(), gripper=_gripper(a.get("gripper")),
                                   duration=float(a.get("duration", self.default_duration))))
        return goals, bool(obj.get("done", False)), str(obj.get("thought", ""))
