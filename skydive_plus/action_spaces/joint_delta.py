from __future__ import annotations

import math

import numpy as np

from ..core.registry import register
from ..core.types import JointGoal
from .base import ParseError, StepActions
from .ee_delta import _gripper


@register("action_space", "joint_delta")
class JointDelta(StepActions):
    """Per-joint angle changes in degrees. Pair with controller `joint_position`."""

    def step_example(self):
        return '"joints": [d1, d2, ...], "gripper": "open"|"close"|"keep"'

    def step_help(self):
        return ("- joints: change of every arm joint in degrees, same order as sensors.joint_pos "
                "(which is in radians); small steps (<10).")

    def instructions(self):
        return f"""Reply with ONE JSON object and nothing else:
{{"thought": "<what you see and why you move this way, one or two short sentences>", "actions": [{{{self.step_example()}, "duration": s}}], "done": false}}
{self.step_help()}
- Give 1-{self.max_actions} actions. "done": true only when the task is finished."""

    def step_goal(self, step, ref, duration):
        q = np.asarray(ref["q"], float)
        d = np.asarray(step.get("joints", [0] * len(q)), float)
        if d.shape != q.shape:
            raise ParseError(f"'joints' needs {len(q)} numbers")
        return JointGoal(q=q + np.radians(d), gripper=_gripper(step.get("gripper")), duration=duration)
