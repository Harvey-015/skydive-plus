from __future__ import annotations

import math

import numpy as np

from ..core.registry import register
from ..core.types import EEGoal
from .base import ActionSpace, ParseError, extract_json


def _gripper(v):
    if v is None:
        return None
    if isinstance(v, str):
        v = v.strip().lower()
        if v in ("open", "release"):
            return 0.0
        if v in ("close", "closed", "grasp", "grip"):
            return 1.0
        if v in ("", "keep", "none", "hold"):
            return None
        raise ParseError(f"bad gripper value {v!r}")
    return float(np.clip(float(v), 0, 1))


@register("action_space", "ee_delta")
class EEDelta(ActionSpace):
    """Small Cartesian moves of the gripper tip, Skydive-style: the model looks at the
    frame and nudges the tool, a chunk of a few steps at a time."""

    def __init__(self, unit: str = "cm", max_actions: int = 5, default_duration: float = 0.5):
        self.scale = {"m": 1.0, "cm": 0.01, "mm": 0.001}[unit]
        self.unit = unit
        self.max_actions = max_actions
        self.default_duration = default_duration

    def instructions(self) -> str:
        return f"""Reply with ONE JSON object and nothing else:
{{"thought": "<what you see and why you move this way, one or two short sentences>",
  "actions": [{{"move": [dx, dy, dz], "rotate": dyaw, "gripper": "open"|"close"|"keep", "duration": seconds}}],
  "done": false}}
- move: gripper-tip displacement in {self.unit}, robot base frame: +x forward (away from robot base),
  +y to the robot's left, +z up. Use small steps (1-5 {self.unit} near objects, up to 10 in free space).
- rotate: yaw change of the gripper around the vertical axis, in degrees (+ = counter-clockwise seen from above).
- gripper: "close" to grasp, "open" to release, "keep" to leave it.
- duration: seconds to execute that step (0.2 - 2.0).
- Give 1-{self.max_actions} actions; they run in order, then you will see a new frame.
- Set "done": true only when the task is finished."""

    def json_schema(self):
        return {
            "type": "object", "additionalProperties": False,
            "required": ["thought", "actions", "done"],
            "properties": {
                "thought": {"type": "string"},
                "done": {"type": "boolean"},
                "actions": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["move", "rotate", "gripper", "duration"],
                    "properties": {
                        "move": {"type": "array", "items": {"type": "number"}},
                        "rotate": {"type": "number"},
                        "gripper": {"type": "string", "enum": ["open", "close", "keep"]},
                        "duration": {"type": "number"}}}}},
        }

    def parse(self, text, ref):
        obj = extract_json(text)
        acts = obj.get("actions", [])
        if isinstance(acts, dict):
            acts = [acts]
        if not isinstance(acts, list):
            raise ParseError("'actions' must be a list")
        pos = np.asarray(ref["pos"], float).copy()
        yaw = float(ref["yaw"])
        goals = []
        for a in acts[: self.max_actions]:
            move = a.get("move", [0, 0, 0]) or [0, 0, 0]
            if len(move) != 3:
                raise ParseError("'move' needs 3 numbers")
            pos = pos + np.asarray(move, float) * self.scale
            yaw = yaw + math.radians(float(a.get("rotate", 0) or 0))
            goals.append(EEGoal(pos=pos.copy(), yaw=yaw, gripper=_gripper(a.get("gripper")),
                                duration=float(a.get("duration", self.default_duration))))
        return goals, bool(obj.get("done", False)), str(obj.get("thought", ""))
