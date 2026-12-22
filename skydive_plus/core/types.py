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


@dataclass
class EEGoal(Goal):
    pos: np.ndarray | None = None  # absolute TCP position, base frame [m]
    yaw: float | None = None       # TCP yaw around world z [rad]


@dataclass
class JointGoal(Goal):
    q: np.ndarray | None = None    # absolute arm joint targets [rad]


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
