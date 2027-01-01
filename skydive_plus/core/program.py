"""Carries out what a model-written program asks for, inside the control loop."""
from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..code_runners.base import Cancel, CodeRunner, Exit, GripperRequest, MoveRequest
from .types import EEGoal

STEP = 0.05            # m: long moves are cut into pieces, each checked by the safety layer
TURN = math.radians(20)
SPEED = 0.15           # m/s when the program does not say how long a move should take
TURN_SPEED = math.radians(60)
GRIP_TIME = 0.8        # s for the fingers to close or open
SETTLE = 0.5           # s at most for the arm to arrive after the last piece
NEAR = 0.01            # m: a move that ends further away than this has failed
MAX_WAITING = 50       # requests per arm


@dataclass
class _Job:
    request: MoveRequest | GripperRequest
    goals: deque | None = None             # None: not started
    notes: list[str] = field(default_factory=list)
    settle_until: float | None = None


class ProgramDriver:
    """Each arm works through its own requests, so two arms can move at the same time.
    Every piece of motion passes ``safety.filter``, as the small steps of a model do.

    ``tick`` runs in the physics thread; ``start`` and ``stop`` may come from another one."""

    def __init__(self, runner: CodeRunner, sim, safety, controllers: dict[str, Any], sensors,
                 perception, state_hz: float = 20.0, image_hz: float = 5.0):
        for c in controllers.values():
            if c.goal_type is not EEGoal:
                raise ValueError("programs move the gripper tip; use controller=diff_ik or direct")
        self.runner, self.sim, self.safety = runner, sim, safety
        self.controllers, self.sensors, self.perception = controllers, sensors, perception
        self.state_dt, self.image_dt = 1 / state_hz, 1 / image_hz
        self._lock = threading.Lock()
        self._code: str | None = None      # to be started
        self._stop: str | None = None      # why to stop
        self._running = False
        self._forget()

    def _forget(self):
        self.jobs: dict[str, deque[_Job]] = {n: deque() for n in self.sim.arms}
        self.notes: list[str] = []
        self._next_state = self._next_image = -math.inf

    def start(self, code: str) -> None:
        with self._lock:
            self._code, self._stop = code, None

    def stop(self, why: str) -> None:
        with self._lock:
            if self._code is not None or self._running:
                self._stop = why

    def busy(self) -> bool:
        with self._lock:
            return self._code is not None or self._running

    def finish(self) -> None:
        """The run is over: end the program without waiting for its last words."""
        with self._lock:
            running, self._running, self._code, self._stop = self._running, False, None, None
        if running:
            self.runner.stop("the run ended")
            self.abort("the run ended")

    def abort(self, why: str) -> None:
        """Fail everything asked for so far; the program goes on and is told."""
        for name, jobs in self.jobs.items():
            while jobs:
                self._answer(name, jobs.popleft(), False, why)

    # ------------------------------------------------------------------ control loop
    def tick(self) -> Exit | None:
        """Call before every control step. Returns how the program ended, once."""
        with self._lock:
            code, self._code = self._code, None
            why, self._stop = self._stop, None
            if code is not None and why is None:
                self._running = True
        if code is not None:
            if why is not None:
                return Exit(None, "", why)
            self._forget()
            self.runner.poll()             # leftovers of the last program
            try:
                self.runner.run(code)
            except Exception as e:
                return self._end(Exit(None, "", f"it could not be started: {e}"))
        elif why is not None:
            self.runner.stop(why)
        if not self._running:
            return None
        for event in self.runner.poll():
            if isinstance(event, Exit):
                return self._end(event)
            self._take(event)
        for name, jobs in self.jobs.items():
            if jobs:
                self._work(name, jobs)
        self._publish()
        return None

    def _end(self, result: Exit) -> Exit:
        self.abort("the program ended")
        for name, c in self.controllers.items():
            if c.busy():
                c.hold(self.sim.arms[name])
        with self._lock:
            self._running = False
        return result

    def _take(self, event) -> None:
        if isinstance(event, Cancel):
            for name, jobs in self.jobs.items():
                for job in list(jobs):
                    if job.request.id == event.id:
                        if job.goals is not None:
                            self.controllers[name].hold(self.sim.arms[name])
                        jobs.remove(job)
                        self._answer(name, job, False, "cancelled")
            return
        if event.arm not in self.jobs:
            self.runner.answer(event.id, False, f"no arm named {event.arm!r}")
        elif isinstance(event, MoveRequest) and not (
                len(event.pos) == 3 and np.isfinite([*event.pos, event.rotate_deg, event.duration]).all()):
            self._answer(event.arm, _Job(event), False, "the target is not a finite position")
        elif len(self.jobs[event.arm]) >= MAX_WAITING:
            self._answer(event.arm, _Job(event), False, "too many requests at once")
        else:
            self.jobs[event.arm].append(_Job(event))

    def _plan(self, r: MoveRequest | GripperRequest, ref: dict) -> deque:
        if isinstance(r, GripperRequest):
            return deque([EEGoal(pos=ref["pos"], yaw=ref["yaw"], gripper=float(r.close), duration=GRIP_TIME)])
        start, way = np.asarray(ref["pos"], float), np.asarray(r.pos, float) - ref["pos"]
        # the workspace is far smaller than this; a wild target must not plan endless pieces
        dist = float(np.linalg.norm(way))
        if dist > 2.0:
            way, dist = way * (2.0 / dist), 2.0
        turn = math.radians(float(np.clip(r.rotate_deg, -360, 360)))
        n = max(1, math.ceil(dist / STEP - 1e-6), math.ceil(abs(turn) / TURN - 1e-6))
        total = r.duration if r.duration > 0 else max(dist / SPEED, abs(turn) / TURN_SPEED, 0.2)
        return deque(EEGoal(pos=start + way * (i / n), yaw=ref["yaw"] + turn * (i / n), duration=total / n)
                     for i in range(1, n + 1))

    def _work(self, name: str, jobs: deque) -> None:
        arm, controller, job = self.sim.arms[name], self.controllers[name], jobs[0]
        if controller.busy():
            return
        if job.goals is None:
            job.goals = self._plan(job.request, controller.reference(arm))
        while job.goals:
            goal, notes = self.safety.filter(job.goals.popleft(), controller.reference(arm), arm)
            for n in notes:
                if n not in job.notes:
                    job.notes.append(n)
            if goal is not None:
                controller.set_goal(goal, arm)
                return
        now = self.sim.time
        if isinstance(job.request, MoveRequest):
            pos = arm.tcp_pose()[0]
            if job.settle_until is None:
                job.settle_until = now + SETTLE
            if now < job.settle_until and np.linalg.norm(controller.reference(arm)["pos"] - pos) > 0.002:
                return
            off = float(np.linalg.norm(np.asarray(job.request.pos) - pos))
            ok = off < NEAR
            text = "; ".join(job.notes + ([] if ok else [f"stopped {off * 100:.1f} cm from the target"]))
        else:
            ok, text = True, ""
        jobs.popleft()
        prefix = f"{name}: " if name else ""
        self.notes += [t for n in job.notes if (t := prefix + n) not in self.notes]
        self._answer(name, job, ok, text or "ok")

    def _answer(self, name: str, job: _Job, ok: bool, text: str) -> None:
        arm = self.sim.arms[name]
        if isinstance(job.request, MoveRequest):
            self.runner.answer(job.request.id, ok, text, pos=[float(v) for v in arm.tcp_pose()[0]])
        else:
            self.runner.answer(job.request.id, ok, text, touching=self._touching(arm))

    def _touching(self, arm) -> bool:
        return any(s.read(arm).get("touching", False) for s in self.sensors)

    def _publish(self) -> None:
        now = self.sim.time
        if now >= self._next_state:
            self._next_state = now + self.state_dt
            self.runner.publish_state(now, {
                n: {"q": [float(v) for v in a.arm_q()], "pos": [float(v) for v in p],
                    "quat": quat_xyzw(R), "touching": self._touching(a)}
                for n, a in self.sim.arms.items() for p, R in [a.tcp_pose()]})
        wanted = self.runner.cameras_wanted()
        if wanted and now >= self._next_image:
            self._next_image = now + self.image_dt
            for cam, img in self.perception.capture(self.sim).items():
                if cam in wanted:
                    view = None if cam in self.perception.names else self.sim.camera_view(cam)
                    if view:               # the ROS convention: x right, y down, z forward
                        pos, R, fovy = view
                        view = {"pos": [float(v) for v in pos], "quat": quat_xyzw(R * [1, -1, -1]),
                                "fovy_deg": float(fovy)}
                    self.runner.publish_image(now, cam, np.ascontiguousarray(img), view)


def quat_xyzw(R) -> list[float]:
    """Rotation matrix to quaternion, the numerically safe way for any rotation."""
    R = np.asarray(R, float)
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    w, v = np.linalg.eigh(K)               # uses the lower triangle
    q = v[:, np.argmax(w)]
    return [float(x) for x in (q if q[3] >= 0 else -q)]
