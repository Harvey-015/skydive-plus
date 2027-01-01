"""ROS 2 programs in a Docker container without network.

The ROS nodes (the platform's side and the program) all live in the container; the platform
itself needs no ROS and talks to it over the container's stdin/stdout. So this works wherever
Docker runs, a program cannot reach the computer, its files or the internet, and ROS 2 discovery
cannot find other robots on the local network.
"""
from __future__ import annotations

import json
import math
import queue
import struct
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from ..core.registry import register
from .base import Cancel, CodeRunner, Exit, GripperRequest, MoveRequest

FILES = Path(__file__).parent / "ros2_image"
BOOT = ("import sys; n = int(sys.stdin.buffer.readline()); "
        "exec(compile(sys.stdin.buffer.read(n), 'host.py', 'exec'))")
MAX_MESSAGE = 1 << 20


@register("code_runner", "ros2")
class Ros2Docker(CodeRunner):
    def __init__(self, image: str = "skydive-ros2", timeout: float = 120.0, memory: str = "2g",
                 cpus: float = 2.0, start_timeout: float = 60.0):
        self.image, self.timeout = image, float(timeout)
        self.memory, self.cpus, self.start_timeout = memory, cpus, start_timeout
        self.proc: subprocess.Popen | None = None
        self._run = 0
        self._deadline = math.inf         # a program still running then takes the container with it
        self._wanted: list[str] = []
        self._arms: list[str] = [""]
        self._cameras: list[str] = []

    # ------------------------------------------------------------------ container
    def start(self, arms, cameras):
        self._arms, self._cameras = list(arms), list(cameras)
        self._check_docker()
        self._launch()

    def _check_docker(self) -> None:
        try:
            r = subprocess.run(["docker", "image", "inspect", self.image], capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=30)
        except FileNotFoundError:
            raise RuntimeError("ROS 2 programs run in Docker, and the 'docker' command was not found; "
                               "install Docker (Docker Desktop on Windows)") from None
        except subprocess.TimeoutExpired:
            raise RuntimeError("Docker does not answer; is it running?") from None
        if r.returncode:
            if "no such image" in r.stderr.lower():
                raise RuntimeError(f"Docker image {self.image!r} is missing; build it once with:\n"
                                   f'  docker build -t {self.image} "{FILES}"')
            raise RuntimeError(f"Docker is not usable: {r.stderr.strip()}")

    def _launch(self) -> None:
        self.name = f"skydive-ros2-{uuid.uuid4().hex[:12]}"
        cmd = ["docker", "run", "--rm", "-i", "--init", "--name", self.name, "--pull", "never",
               "--network", "none", "--read-only", "--tmpfs", "/tmp:size=256m,mode=1777",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "1000:1000",
               "--pids-limit", "256", "--memory", str(self.memory), "--cpus", str(self.cpus),
               "--shm-size", "256m", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
               self.image, "python3", "-c", BOOT]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
        self._inbox: "queue.Queue[dict]" = queue.Queue()
        self._outbox: "queue.Queue[bytes | None]" = queue.Queue()
        self._errors: deque[str] = deque(maxlen=20)
        self._wanted = []
        ready = threading.Event()
        # the threads keep their own container's objects, also when a new one is started
        for target, args in ((self._read, (self.proc, self._inbox, ready)),
                             (self._write, (self.proc, self._outbox)),
                             (self._read_errors, (self.proc, self._errors))):
            threading.Thread(target=target, args=args, daemon=True).start()
        source = (FILES / "host.py").read_bytes()
        self._outbox.put(f"{len(source)}\n".encode() + source)
        self._send(op="init", arms=self._arms, cameras=self._cameras)
        if not ready.wait(self.start_timeout) or self.proc.poll() is not None:
            errors = "\n".join(self._errors)
            self.close()
            raise RuntimeError(f"the ROS 2 container did not start: {errors or 'no answer'}")

    def _send(self, data: bytes = b"", **msg) -> None:
        text = json.dumps(msg).encode()
        self._outbox.put(struct.pack(">II", len(text), len(data)) + text + data)

    @staticmethod
    def _write(proc, outbox) -> None:
        try:
            while (item := outbox.get()) is not None:
                proc.stdin.write(item)
                proc.stdin.flush()
            proc.stdin.close()
        except (OSError, ValueError):
            pass                            # the container ended; _read reports it

    @staticmethod
    def _read(proc, inbox, ready) -> None:
        try:
            while len(head := proc.stdout.read(8)) == 8:
                n, m = struct.unpack(">II", head)
                if n > MAX_MESSAGE or m:
                    break
                msg = json.loads(proc.stdout.read(n))
                if msg["op"] == "ready":
                    ready.set()
                else:
                    inbox.put(msg)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        inbox.put({"op": "lost"})
        ready.set()

    @staticmethod
    def _read_errors(proc, errors) -> None:
        for line in proc.stderr:
            errors.append(line.decode("utf-8", "replace").rstrip())

    def close(self):
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        self._outbox.put(None)              # end of input: the container ends by itself
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._remove()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _remove(self) -> None:
        try:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=20)
        except subprocess.TimeoutExpired:
            pass

    # ------------------------------------------------------------------ programs
    def run(self, code):
        if self.proc is None or self.proc.poll() is not None:
            self._launch()                  # a program brought the last container down
        self._run += 1
        self._deadline = time.monotonic() + self.timeout + 10
        self._send(op="run", run=self._run, code=code, timeout=self.timeout)

    def stop(self, why):
        self._deadline = min(self._deadline, time.monotonic() + 5)
        self._send(op="stop", why=why)

    def poll(self):
        out = []
        if time.monotonic() > self._deadline:
            self._deadline = math.inf
            threading.Thread(target=self._remove, daemon=True).start()     # then "lost" arrives
        while True:
            try:
                m = self._inbox.get_nowait()
            except queue.Empty:
                return out
            try:
                if (event := self._event(m)) is not None:
                    out.append(event)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue                    # not a message our side sends: ignore it

    def _event(self, m: dict):
        op = m["op"]
        if op == "move":
            pos = [float(v) for v in m["pos"]]
            rotate, duration = float(m["rotate_deg"]), float(m["duration"])
            return MoveRequest(int(m["id"]), str(m["arm"]), pos, rotate, duration)
        if op == "gripper":
            return GripperRequest(int(m["id"]), str(m["arm"]), bool(m["close"]))
        if op == "cancel":
            return Cancel(int(m["id"]))
        if op == "cameras":
            self._wanted = [c for c in m["names"] if c in self._cameras]
        elif op == "exit" and m["run"] == self._run:
            self._wanted, self._deadline = [], math.inf
            return Exit(None if m["code"] is None else int(m["code"]), str(m["output"]), str(m["why"]))
        elif op == "lost":
            self._deadline = math.inf
            return Exit(None, "\n".join(self._errors), "the ROS 2 container ended")
        return None

    def answer(self, request, success, message, **values):
        self._send(op="answer", id=request, success=success, message=message, **values)

    def publish_state(self, t, arms):
        self._send(op="state", t=t, arms=arms)

    def cameras_wanted(self):
        return self._wanted

    def publish_image(self, t, camera, image, view):
        if self._outbox.qsize() > 20:       # the container does not keep up: skip this picture
            return
        h, w = image.shape[:2]
        self._send(image.tobytes(), op="image", t=t, camera=camera, width=w, height=h,
                   view=view and {**view, "fovy": math.radians(view["fovy_deg"])})

    # ------------------------------------------------------------------ prompt
    def instructions(self):
        multi = self._arms != [""]
        arm = "/<arm>" if multi else ""
        arms = (f"\nThe robot has {len(self._arms)} arms; <arm> is one of: {', '.join(self._arms)}. Requests to "
                "different arms run at the same time. Keep the arms apart: they are stopped when they come too close."
                if multi else "")
        return f"""The program runs with ROS 2 Jazzy (rclpy, Python 3.12, numpy; no internet, no other packages) for at
most {self.timeout:g} seconds. All positions are in metres in the "world" frame: +x away from the robot base,
+y to the robot's left, +z up, table top at z = 0. ROS message fields need real floats (0.0, not 0).{arms}

Actions (package skydive_interfaces; wait for the result of each before the next one):
- {arm}/move (Move): straight move of the gripper tip. Goal: position (Point, absolute), rotate_deg (relative to now),
  duration (s, 0 = choose). Result: success, message, position (where the tip really is).
  Every move goes through a safety layer that limits the workspace and speed; then success is false.
- {arm}/gripper (Gripper): goal: close (bool). Result: success, message, touching (bool).
Topics:
- {arm}/tcp_pose (geometry_msgs/PoseStamped): gripper tip. {arm}/touching (std_msgs/Bool). /joint_states (sensor_msgs/JointState).
- /camera/<name>/image_raw (sensor_msgs/Image, rgb8), /camera/<name>/camera_info (sensor_msgs/CameraInfo),
  /camera/<name>/pose (PoseStamped: optical frame, x right, y down, z forward; quaternion to world).
  Cameras: {', '.join(self._cameras) or 'none'}. camera_info and pose are only sent for calibrated cameras.

A complete program to build on:
```python
{(FILES / 'skeleton.py').read_text(encoding='utf-8')}```"""
