"""Real AgileX PiPER behind the same interface as the simulator.

The rest of the platform keeps talking to a ``SimBackend``; this one sends joint targets
to the arm over CAN and reads the measured joints back. A MuJoCo "twin" of the arm,
updated from the measured joints, provides the tool pose and Jacobian for the Cartesian
controller and a rendered view for the UI. Scene objects in the twin are not tracked
(use a real camera, ``perception=webcam``, to see the table).

Safety (controlling the real arm is an L3 action in this project):
- ``driver: fake`` (default) never touches hardware: a software arm follows the commands.
- ``driver: sdk`` talks to the arm and only starts if the environment variable
  ``SKYDIVE_ALLOW_REAL_ROBOT=1`` is set in the shell that runs it.
- Joint targets are clipped to the PiPER's documented limits and rate-limited
  (``max_joint_speed``); ``reset`` moves home slowly. Closing holds the current pose
  and does not disable the motors (a disabled arm can drop).

Status: written against piper_sdk 0.6.2 (C_PiperInterface_V2); not yet run on a real arm.
"""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod

import numpy as np

from .base import SimBackend

# PiPER joint limits from piper_sdk's JointCtrl documentation (degrees)
REAL_LIMITS_DEG = np.array([(-150, 150), (0, 180), (-170, 0), (-100, 100), (-70, 70), (-120, 120)], float)
ALLOW_ENV = "SKYDIVE_ALLOW_REAL_ROBOT"


class PiperDriver(ABC):
    """The thin layer that talks to the arm. Angles in radians, gripper opening in metres."""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def read_q(self) -> np.ndarray: ...

    @abstractmethod
    def read_gripper(self) -> float: ...

    @abstractmethod
    def command_q(self, q: np.ndarray) -> None: ...

    @abstractmethod
    def command_gripper(self, width: float) -> None: ...

    def wait(self, dt: float) -> None:
        """Let dt seconds of real time pass."""
        time.sleep(dt)

    def hold(self) -> None:
        """Stop moving: command the current measured pose."""
        self.command_q(self.read_q())


class FakePiperDriver(PiperDriver):
    """Software stand-in for the arm: joints move toward the command at a limited speed.
    Time is simulated, so tests do not wait in real time. Records every command."""

    def __init__(self, q0=None, speed: float = 2.0, gripper_speed: float = 0.1):
        self.q = np.zeros(6) if q0 is None else np.asarray(q0, float).copy()
        self.q_cmd = self.q.copy()
        self.width = 0.0
        self.width_cmd = 0.0
        self.speed, self.gripper_speed = speed, gripper_speed
        self.commands: list[np.ndarray] = []
        self.connected = False

    def connect(self):
        self.connected = True

    def read_q(self):
        return self.q.copy()

    def read_gripper(self):
        return self.width

    def command_q(self, q):
        self.q_cmd = np.asarray(q, float).copy()
        self.commands.append(self.q_cmd.copy())

    def command_gripper(self, width):
        self.width_cmd = float(width)

    def wait(self, dt):
        self.q += np.clip(self.q_cmd - self.q, -self.speed * dt, self.speed * dt)
        self.width += float(np.clip(self.width_cmd - self.width, -self.gripper_speed * dt,
                                    self.gripper_speed * dt))


class PiperSDKDriver(PiperDriver):
    """The real arm through AgileX's piper_sdk (``pip install piper_sdk``; Linux with a
    CAN adapter brought up as ``can0``). Units: SDK joints in 0.001 deg, gripper 0.001 mm."""

    def __init__(self, can_port: str = "can0", speed_percent: int = 30,
                 gripper_effort: float = 1.0, enable_timeout: float = 5.0):
        from piper_sdk import C_PiperInterface_V2
        self.arm = C_PiperInterface_V2(can_port)
        self.speed = int(np.clip(speed_percent, 1, 100))
        self.effort = int(np.clip(gripper_effort, 0, 5) * 1000)
        self.enable_timeout = enable_timeout

    def connect(self):
        self.arm.ConnectPort()
        t0 = time.monotonic()
        while not self.arm.EnablePiper():
            if time.monotonic() - t0 > self.enable_timeout:
                raise RuntimeError("PiPER did not enable (check power, CAN and emergency stop)")
            time.sleep(0.01)
        self.arm.GripperCtrl(0, self.effort, 0x01, 0)

    def read_q(self):
        js = self.arm.GetArmJointMsgs().joint_state
        deg = [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]
        return np.radians(np.asarray(deg, float) / 1000.0)

    def read_gripper(self):
        return self.arm.GetArmGripperMsgs().gripper_state.grippers_angle / 1e6

    def command_q(self, q):
        mdeg = [int(round(v)) for v in np.degrees(np.asarray(q, float)) * 1000.0]
        self.arm.MotionCtrl_2(0x01, 0x01, self.speed, 0x00)      # CAN control, MOVE J
        self.arm.JointCtrl(*mdeg)

    def command_gripper(self, width):
        self.arm.GripperCtrl(int(round(max(0.0, width) * 1e6)), self.effort, 0x01, 0)


class PiperReal(SimBackend):
    def __init__(self, driver: str = "fake", can_port: str = "can0", speed_percent: int = 30,
                 max_joint_speed: float = 0.6, home_speed: float = 0.3, timestep: float = 0.01,
                 gripper_effort: float = 1.0):
        if driver == "sdk":
            if os.environ.get(ALLOW_ENV) != "1":
                raise PermissionError(
                    f"driver 'sdk' moves the real PiPER. Set {ALLOW_ENV}=1 in this shell only "
                    "when the arm is clear, the emergency stop is in reach and you mean it.")
            self.driver: PiperDriver = PiperSDKDriver(can_port, speed_percent, gripper_effort)
        elif driver == "fake":
            self.driver = FakePiperDriver()
        else:
            raise ValueError(f"unknown PiPER driver {driver!r} (fake or sdk)")
        self.driver_name = driver
        self.max_speed, self.home_speed = max_joint_speed, home_speed
        self._dt = timestep
        self._t = 0.0

    # ------------------------------------------------------------------ build
    def load(self, arm, end_effector, scene) -> None:
        if len(arm.joints) != 6:
            raise ValueError("piper_real needs the 6-joint PiPER arm config (arm=piper)")
        from .mujoco_backend import MujocoBackend
        self.arm, self.ee, self.scene = arm, end_effector, scene
        self.twin = MujocoBackend()
        self.twin.load(arm, end_effector, scene)
        lo, hi = self.twin.arm_limits()
        real = np.radians(REAL_LIMITS_DEG)
        self._lo, self._hi = np.maximum(lo, real[:, 0]), np.minimum(hi, real[:, 1])
        self.camera_names = self.twin.camera_names
        if isinstance(self.driver, FakePiperDriver):
            self.driver.q = np.clip(np.asarray(arm.home_q, float), self._lo, self._hi)
            self.driver.q_cmd = self.driver.q.copy()
        self.driver.connect()
        self._q = self.driver.read_q()
        self._q_cmd = self._q.copy()
        self._grip = 0.0
        self._sync_twin()

    def _sync_twin(self):
        import mujoco
        d = self.twin.data
        d.qpos[self.twin._qadr] = self._q
        d.ctrl[self.twin._act] = self._q
        mujoco.mj_kinematics(self.twin.model, d)
        mujoco.mj_comPos(self.twin.model, d)

    def reset(self, seed: int | None = None) -> None:
        import mujoco
        self.twin.reset(seed)                     # scene randomisation in the twin only
        self._t = 0.0
        self.set_gripper(0.0)
        home = np.clip(np.asarray(self.arm.home_q, float), self._lo, self._hi)
        q = self.driver.read_q()
        n = max(1, int(np.ceil(np.max(np.abs(home - q)) / (self.home_speed * self._dt))))
        for i in range(1, n + 1):                 # slow straight line in joint space
            self.driver.command_q(q + (home - q) * i / n)
            self.driver.wait(self._dt)
        self._q = self.driver.read_q()
        self._q_cmd = home.copy()
        self._sync_twin()
        mujoco.mj_forward(self.twin.model, self.twin.data)
        self._sync_twin()

    def step(self, n: int = 1) -> None:
        dt = n * self._dt
        # never ask for more than max_joint_speed, whatever the controller wants
        target = self._q + np.clip(self._q_cmd - self._q, -self.max_speed * dt, self.max_speed * dt)
        self.driver.command_q(target)
        self.driver.wait(dt)
        self._q = self.driver.read_q()
        self._t += dt
        self._sync_twin()

    @property
    def time(self) -> float:
        return self._t

    @property
    def timestep(self) -> float:
        return self._dt

    # ------------------------------------------------------------------ arm
    def arm_q(self):
        return self._q.copy()

    def arm_limits(self):
        return self._lo, self._hi

    def set_arm_targets(self, q):
        self._q_cmd = np.clip(np.asarray(q, float), self._lo, self._hi)

    def arm_targets(self):
        return self._q_cmd.copy()

    def set_gripper(self, cmd: float) -> None:
        self._grip = float(np.clip(cmd, 0, 1))
        per_finger = float(np.atleast_1d(self.ee.ctrl_for(self._grip))[0])
        self.driver.command_gripper(2 * per_finger)

    def gripper_cmd(self) -> float:
        return self._grip

    def tcp_pose(self):
        return self.twin.tcp_pose()

    def tcp_jacobian(self):
        return self.twin.tcp_jacobian()

    # ------------------------------------------------------------------ world
    def render(self, camera, width, height):
        return self.twin.render(camera, width, height)      # the twin's view of the arm

    def project(self, camera, point, aspect):
        return self.twin.project(camera, point, aspect)

    def body_pos(self, name):
        return self.twin.body_pos(name)                     # twin only: not the real table

    def set_free_body_pose(self, body, pos, quat=(1, 0, 0, 0)):
        self.twin.set_free_body_pose(body, pos, quat)

    @property
    def model(self):
        return self.twin.model

    @property
    def data(self):
        return self.twin.data

    def contact_force(self, bodies):
        return 0.0                                          # no touch sensing on the real arm yet

    def close(self):
        try:
            self.driver.hold()
        finally:
            self.twin.close()
