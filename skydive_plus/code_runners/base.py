from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class MoveRequest:
    """The program asks for a straight move of one gripper tip. Nothing in it is trusted."""
    id: int
    arm: str
    pos: list[float]
    rotate_deg: float = 0.0
    duration: float = 0.0          # 0 = choose


@dataclass
class GripperRequest:
    id: int
    arm: str
    close: bool


@dataclass
class Cancel:
    """The program no longer wants request ``id``."""
    id: int


@dataclass
class Exit:
    """The program has ended."""
    code: int | None               # None: it was stopped
    output: str                    # the end of what it printed, errors included
    why: str = ""                  # why it was stopped


class CodeRunner(ABC):
    """Runs programs written by a model, away from the platform. A program can only ask for
    motions; the platform decides (safety layer, controller) and answers each request.

    All methods are called from the control loop and must not block it."""

    @abstractmethod
    def start(self, arms: list[str], cameras: list[str]) -> None:
        """Get ready to run programs (may take a while). A single arm is named ``""``."""

    @abstractmethod
    def instructions(self) -> str:
        """For the model: what a program can read and ask for, with a working skeleton."""

    @abstractmethod
    def run(self, code: str) -> None: ...

    @abstractmethod
    def poll(self) -> list[MoveRequest | GripperRequest | Cancel | Exit]:
        """What has come from the program since the last call."""

    @abstractmethod
    def answer(self, request: int, success: bool, message: str, **values: Any) -> None:
        """Tell the program how its request ended."""

    @abstractmethod
    def stop(self, why: str) -> None:
        """Kill the program; an ``Exit`` follows."""

    @abstractmethod
    def publish_state(self, t: float, arms: dict[str, dict[str, Any]]) -> None: ...

    def cameras_wanted(self) -> list[str]:
        """Cameras the program is listening to; only these need rendering."""
        return []

    def publish_image(self, t: float, camera: str, image: np.ndarray, view: dict | None) -> None:
        """``view``: SimBackend.camera_view, None for an uncalibrated camera."""

    def close(self) -> None:
        pass
