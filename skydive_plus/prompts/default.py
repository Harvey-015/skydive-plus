from __future__ import annotations

import json
from pathlib import Path

from ..core.registry import register
from ..core.types import Observation
from .base import Prompt, Turn

TEMPLATES = Path(__file__).parent / "templates"


@register("prompt", "default")
class DefaultPrompt:
    """System prompt from a template + rolling history.

    Old turns keep only their text (state + the model's reply); images are sent for the
    newest turn only, which keeps latency and cost low."""

    def __init__(self, template: str = "default.md", history: int = 6,
                 include_state: bool = True, include_sensors: bool = True):
        path = Path(template)
        self.template = (path if path.is_absolute() else TEMPLATES / template).read_text(encoding="utf-8")
        self.history = history
        self.include_state = include_state
        self.include_sensors = include_sensors

    def reset(self, *, task: str, scene: str, robot: str, action_format: str) -> None:
        self.system = self.template.format(task=task, scene=scene, robot=robot,
                                           action_format=action_format)
        self.turns: list[Turn] = []

    def build(self, obs: Observation, feedback: list[str]) -> Prompt:
        lines = [f"t = {obs.t:.2f} s. Cameras: {', '.join(obs.images) or 'none'}."]
        if self.include_state:
            lines.append("state: " + json.dumps(obs.state))
        if self.include_sensors and obs.sensors:
            lines.append("sensors: " + json.dumps(obs.sensors))
        if feedback:
            lines.append("notes: " + "; ".join(feedback))
        lines.append(f"Task: {obs.task}")
        self.turns.append(Turn("user", "\n".join(lines), dict(obs.images)))
        keep = self.turns[-(2 * self.history + 1):]
        while keep and keep[0].role != "user":
            keep = keep[1:]
        turns = [Turn(t.role, t.text, t.images if t is keep[-1] else {}) for t in keep]
        return Prompt(self.system, turns)

    def record(self, reply: str) -> None:
        self.turns.append(Turn("assistant", reply))
