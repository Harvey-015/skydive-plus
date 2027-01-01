from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class SimBackend(ABC):
    """Physics engine adapter. The rest of the platform only talks to this API,
    so PyBullet / Isaac / a real-robot driver can replace MuJoCo by implementing it."""

    @abstractmethod
    def load(self, arm, end_effector, scene) -> None: ...

    @abstractmethod
    def reset(self, seed: int | None = None) -> None: ...

    @abstractmethod
    def step(self, n: int = 1) -> None: ...

    @property
    @abstractmethod
    def time(self) -> float: ...

    @property
    @abstractmethod
    def timestep(self) -> float: ...

    @property
    def arms(self) -> dict[str, Any]:
        """Every arm by name. Each value offers the arm methods below, for that arm only;
        a robot with one arm is just ``{"": self}``."""
        return {"": self}

    @property
    def multi_arm(self) -> bool:
        return len(self.arms) > 1

    def arm_distance(self, limit: float) -> float:
        """Smallest gap between two different arms [m]; ``limit`` if it is larger."""
        return limit

    def expand_cameras(self, names) -> list[str]:
        """``gripper`` stands for the wrist camera of every arm."""
        out: list[str] = []
        for n in names:
            out += [f"gripper_{a}" for a in self.arms] if n == "gripper" and self.multi_arm else [n]
        return out

    # --- arm (of a multi-arm robot: the first one) -------------------------
    @abstractmethod
    def arm_q(self) -> np.ndarray: ...

    @abstractmethod
    def arm_limits(self) -> tuple[np.ndarray, np.ndarray]: ...

    @abstractmethod
    def set_arm_targets(self, q: np.ndarray) -> None: ...

    @abstractmethod
    def arm_targets(self) -> np.ndarray: ...

    @abstractmethod
    def set_gripper(self, cmd: float) -> None: ...

    @abstractmethod
    def gripper_cmd(self) -> float: ...

    @abstractmethod
    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(position[3], rotation matrix[3x3]) of the tool centre point in world frame."""

    @abstractmethod
    def tcp_jacobian(self) -> np.ndarray:
        """6 x n_arm_joints Jacobian (linear; angular) at the TCP."""

    # --- world -------------------------------------------------------------
    @abstractmethod
    def render(self, camera: str, width: int, height: int) -> np.ndarray: ...

    def project(self, camera: str, point, aspect: float) -> tuple[float, float] | None:
        """Where a world point appears in a camera image, as fractions of its width and
        height from the top left; None if unknown or behind the camera."""
        return None

    def camera_view(self, camera: str) -> tuple[np.ndarray, np.ndarray, float] | None:
        """(position, rotation matrix, vertical field of view in degrees) of a camera in the
        world; it looks along its -z axis, +y is up in the picture. None if unknown."""
        return None

    @abstractmethod
    def body_pos(self, name: str) -> np.ndarray: ...

    @abstractmethod
    def contact_force(self, bodies: list[str]) -> float:
        """Total normal contact force on the given bodies [N] (touch placeholder)."""

    def touches(self, body: str) -> bool:
        """Do this arm's fingers touch the given scene body?"""
        raise NotImplementedError

    def launch_viewer(self):
        return None

    def sync_viewer(self) -> None:
        pass

    def close(self) -> None:
        pass
