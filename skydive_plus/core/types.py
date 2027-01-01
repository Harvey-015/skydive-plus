"""Data passed between modules. Kept deliberately plain so any backend can fill it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Observation:
    t: float                                   # sim time [s]
    images: dict[str, np.ndarray] = field(default_factory=dict)   # camera name -> HxWx3 uint8
    state: dict[str, Any] = field(default_factory=dict)           # robot state (ee pose, joints, gripper)
    sensors: dict[str, Any] = field(default_factory=dict)         # extra sensors (touch, force...)
    privileged: dict[str, Any] = field(default_factory=dict)      # ground truth, never shown to LLMs
    task: str = ""


@dataclass
class Goal:
    """A target the controller tracks for ``duration`` seconds."""
    gripper: float | None = None   # 0 = open, 1 = closed, None = keep
    duration: float = 0.5

    def advance(self, ref: dict[str, Any]) -> dict[str, Any]:
        """The reference after this goal, i.e. where the next relative step starts."""
        return ref


@dataclass
class EEGoal(Goal):
    pos: np.ndarray | None = None  # absolute TCP position, base frame [m]
    yaw: float | None = None       # TCP yaw around world z [rad]

    def advance(self, ref):
        return {**ref, "pos": ref.get("pos") if self.pos is None else self.pos,
                "yaw": ref.get("yaw") if self.yaw is None else self.yaw}


@dataclass
class JointGoal(Goal):
    q: np.ndarray | None = None    # absolute arm joint targets [rad]

    def advance(self, ref):
        return ref if self.q is None else {**ref, "q": self.q}


@dataclass
class MultiGoal(Goal):
    """One goal per arm, started together. Arms that are not named stay where they are.
    ``reference`` dicts of a multi-arm robot are likewise keyed by arm name."""
    goals: dict[str, Goal] = field(default_factory=dict)

    def advance(self, ref):
        return {**ref, **{name: g.advance(ref[name]) for name, g in self.goals.items()}}


@dataclass
class Program(Goal):
    """A whole program instead of one motion; what it asks for becomes goals while it runs
    (see core/program.py)."""
    code: str = ""


@dataclass
class Decision:
    """One brain step: what the model saw, said, and what it turned into."""
    raw: str
    goals: list[Goal]
    done: bool = False
    thought: str = ""
    error: str | None = None
    latency: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
