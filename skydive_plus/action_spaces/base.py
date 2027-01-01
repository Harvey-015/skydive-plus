from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from ..core.types import Goal, MultiGoal


class ParseError(ValueError):
    pass


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply (tolerates ``` fences / prose)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            depth += ch == "{"
            depth -= ch == "}"
            if depth == 0:
                candidates.append(text[start:i + 1])
                break
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ParseError("no JSON object found in model output")


class ActionSpace(ABC):
    """How a model expresses motion: the format it is told to write, and how that text
    becomes controller goals."""

    runner = None              # a CodeRunner, if the model writes programs
    whole_robot = False        # True: handles robots with several arms by itself
    template: str | None = None    # prompt template to use unless the config names one

    @abstractmethod
    def instructions(self) -> str:
        """Format description inserted into the prompt."""

    @abstractmethod
    def parse(self, text: str, ref: dict[str, Any]) -> tuple[list[Goal], bool, str]:
        """-> (goals, done, thought). ``ref`` is the currently commanded target."""

    def json_schema(self) -> dict | None:
        return None


class StepActions(ActionSpace):
    """Replies of the form ``{"thought", "actions": [...], "done"}`` where every action is one
    small step for one arm. Subclasses describe and convert a single step."""

    def __init__(self, max_actions: int = 5, default_duration: float = 0.5):
        self.max_actions = max_actions
        self.default_duration = default_duration

    @abstractmethod
    def step_example(self) -> str:
        """The fields of one step as they appear inside the JSON braces, without duration."""

    @abstractmethod
    def step_help(self) -> str:
        """One bullet line per field."""

    @abstractmethod
    def step_goal(self, step: dict[str, Any], ref: dict[str, Any], duration: float) -> Goal: ...

    def parse(self, text, ref):
        obj = extract_json(text)
        acts = obj.get("actions") or []
        if isinstance(acts, dict):
            acts = [acts]
        if not isinstance(acts, list) or not all(isinstance(a, dict) for a in acts):
            raise ParseError("'actions' must be a list of objects")
        goals = []
        for a in acts[: self.max_actions]:
            goals.append(self.step_goal(a, ref, float(a.get("duration", self.default_duration))))
            ref = goals[-1].advance(ref)
        return goals, bool(obj.get("done", False)), str(obj.get("thought", ""))


class MultiArmActions(StepActions):
    """Any StepActions format for several arms: every action holds one step per arm."""

    def __init__(self, single: ActionSpace, arms: list[str]):
        if not isinstance(single, StepActions):
            raise TypeError(f"{type(single).__name__} does not support robots with several arms")
        super().__init__(single.max_actions, single.default_duration)
        self.single, self.arms = single, list(arms)

    def step_example(self):
        return ", ".join(f'"{n}": {{{self.single.step_example()}}}' for n in self.arms)

    def step_help(self):
        names = " and ".join(f'"{n}"' for n in self.arms)
        return (f"- The robot has {len(self.arms)} arms: {names}. The arms named in one action move at the same time;\n"
                f"  leave an arm out and it stays still. All arms use the same coordinates.\n"
                + self.single.step_help())

    def instructions(self):
        return f"""Reply with ONE JSON object and nothing else:
{{"thought": "<what you see and why you move this way, one or two short sentences>",
  "actions": [{{{self.step_example()}, "duration": seconds}}],
  "done": false}}
{self.step_help()}
- duration: seconds to execute that action (0.2 - 2.0).
- Give 1-{self.max_actions} actions; they run in order, then you will see a new frame.
- Keep the arms apart: they are stopped when they come too close to each other.
- Set "done": true only when the task is finished."""

    def step_goal(self, step, ref, duration):
        unknown = set(step) - set(self.arms) - {"duration"}
        if unknown:
            raise ParseError(f"unknown keys {sorted(unknown)}; name the arm: {self.arms}")
        goals = {n: self.single.step_goal(step[n], ref[n], float(step[n].get("duration", duration)))
                 for n in self.arms if step.get(n)}
        return MultiGoal(goals=goals, duration=duration)
