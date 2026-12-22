from __future__ import annotations

from abc import ABC, abstractmethod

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

    # --- arm -------------------------------------------------------------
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

    @abstractmethod
    def body_pos(self, name: str) -> np.ndarray: ...

    @abstractmethod
    def contact_force(self, bodies: list[str]) -> float:
        """Total normal contact force on the given bodies [N] (touch placeholder)."""

    def launch_viewer(self):
        return None

    def sync_viewer(self) -> None:
        pass

    def close(self) -> None:
        pass
