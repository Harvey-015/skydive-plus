"""The control loop that ties all modules together.

Two timing modes (config ``run.mode``):

* ``realtime`` - physics runs at wall-clock speed in its own thread; the model thinks in a
  second thread on the newest frame and its answer is applied as soon as it arrives
  (``pipelined: true`` lets the model look again while the previous chunk still runs).
  This is the Skydive-style "see -> act -> see" loop; slow models make the robot wait,
  exactly as on real hardware.
* ``sync`` - the simulation pauses while the model thinks. Deterministic and fair for
  comparing slow and fast models.
"""
from __future__ import annotations

import io
import itertools
import math
import threading
import time
import traceback
from collections import deque
from typing import Any

import numpy as np

from ..action_spaces.base import MultiArmActions
from ..controllers.multi import MultiArmController
from .program import ProgramDriver
from .registry import build
from .types import Decision, EEGoal, JointGoal, MultiGoal, Observation, Program

# never repeats, also after a restart, so an open page can tell old steps from new ones
_step_ids = itertools.count(int(time.time() * 1000))


def _jpeg(img) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _tip(live: dict) -> dict:
    if "arms" in live:
        return {"arms": {n: _tip(a) for n, a in live["arms"].items()}}
    return {k: live[k] for k in ("tcp_pos_m", "gripper", "touching") if k in live}


def _describe(goals: list, ref: dict) -> list[dict]:
    """The decision's actions as plain changes (cm, degrees), whatever the action space."""
    out = []
    for g in goals:
        out.append(_change(g, ref))
        ref = g.advance(ref)
    return out


def _change(g, ref: dict) -> dict[str, Any]:
    if isinstance(g, Program):
        return {"program": g.code}
    if isinstance(g, MultiGoal):
        return {"arms": {n: _change(one, ref[n]) for n, one in g.goals.items()}}
    a: dict[str, Any] = {}
    pos, yaw, q = ref.get("pos"), ref.get("yaw"), ref.get("q")
    if isinstance(g, EEGoal):
        if g.pos is not None and pos is not None:
            a["move_cm"] = np.round((g.pos - np.asarray(pos)) * 100, 1).tolist()
        if g.yaw is not None and yaw is not None:
            a["rotate_deg"] = round(math.degrees(g.yaw - yaw), 1)
    elif isinstance(g, JointGoal) and g.q is not None and q is not None:
        a["joints_deg"] = np.round(np.degrees(g.q - np.asarray(q)), 1).tolist()
    if g.gripper is not None:
        a["gripper"] = "close" if g.gripper > 0.5 else "open"
    return a


class Session:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        run = cfg.get("run", {})
        self.mode = run.get("mode", "sync")
        self.control_hz = float(run.get("control_hz", 100))
        self.max_time = float(run.get("max_time", 60))
        self.max_decisions = int(run.get("max_decisions", 200))
        self.stop_on_success = bool(run.get("stop_on_success", True))
        self.pipelined = bool(run.get("pipelined", False))
        self.rt_factor = float(run.get("realtime_factor", 1.0))
        self.ui_cameras = list(run.get("ui_cameras", ["front", "side"]))
        self.ui_fps = float(run.get("ui_fps", 15))
        self.ui_size = tuple(run.get("ui_size", (480, 360)))
        self.seed = run.get("seed", 0)

        self.arm = build("arm", cfg["arm"])
        self.ee = build("end_effector", cfg["end_effector"])
        self.scene = build("scene", cfg["scene"])
        self.sim = build("sim", cfg["sim"])
        self.sim.load(self.arm, self.ee, self.scene)
        self.perception = build("perception", cfg["perception"])
        self.ui_cameras = self.sim.expand_cameras(self.ui_cameras)
        if self.ui_cameras:                 # a real camera is always shown in the UI
            self.ui_cameras += [n for n in self.perception.names if n not in self.ui_cameras]
        self.sensors = [build("sensor", s) for s in cfg.get("sensors", [])]
        self.action_space = build("action_space", cfg["action_space"])
        if self.sim.multi_arm:
            names = list(self.sim.arms)
            if not self.action_space.whole_robot:
                self.action_space = MultiArmActions(self.action_space, names)
            self.controller = MultiArmController({n: build("controller", cfg["controller"]) for n in names})
        else:
            self.controller = build("controller", cfg["controller"])
        self.safety = build("safety", cfg.get("safety") or {"type": "none"})
        prompt = dict(cfg.get("prompt") or {"type": "default"})
        if self.action_space.template and prompt["type"] == "default":
            prompt.setdefault("template", self.action_space.template)
        self.prompt = build("prompt", prompt)
        self.recorder = build("recorder", cfg.get("recorder") or {"type": "none"})
        self.compute = build("compute", cfg.get("compute") or {"type": "local"})
        self.compute.start()
        self.model = build("model", self.compute.configure_model(cfg["model"]))

        self.program: ProgramDriver | None = None
        if self.action_space.runner:
            if self.pipelined:
                raise ValueError("run.pipelined does not work with programs; set it to false")
            controllers = getattr(self.controller, "controllers", {"": self.controller})
            self.program = ProgramDriver(self.action_space.runner, self.sim, self.safety, controllers,
                                         self.sensors, self.perception)
            self.action_space.runner.start(list(self.sim.arms), list(self.perception.capture(self.sim)))

        self.status: dict[str, Any] = {"state": "idle"}
        self.log: deque[dict] = deque(maxlen=200)
        self.steps: deque[dict] = deque(maxlen=200)   # this run's decisions, for the reasoning window
        self.think_start: float | None = None
        self.ui_frames: dict[str, bytes] = {}
        self._next_ui = 0.0
        self.goals: deque = deque()
        self._halt = threading.Event()
        self.notes: list[str] = []        # what the safety layer changed in the last decision
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.task = self.scene.task
        self.custom_task = False
        self.live: dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    def _robot_text(self) -> str:
        return f"{self.arm.description or self.cfg['arm'].get('mjcf')} with {self.ee.description or 'tool'}"

    def observe(self) -> Observation:
        if self.pipelined:        # still moving: the live view follows by itself
            self._update_live()
        else:
            self._show_now()      # the UI shows exactly what the model is about to see
        if hasattr(self.model, "observed"):
            self.model.observed()
        if not self.pipelined:    # the last decision has been carried out: this is its result
            self._close_step()
        state, sensors = {}, {}
        for name, arm in self.sim.arms.items():
            p, R = arm.tcp_pose()
            tcp_yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            state[name] = {"tcp_pos_m": [round(float(v), 4) for v in p],
                           "tcp_yaw_deg": round(tcp_yaw, 1),
                           "gripper": "closed" if arm.gripper_cmd() > 0.5 else "open"}
            sensors[name] = {k: v for s in self.sensors for k, v in s.read(arm).items()}
        if not self.sim.multi_arm:
            (state,), (sensors,) = state.values(), sensors.values()
        return Observation(t=self.sim.time, images=self.perception.capture(self.sim), state=state,
                           sensors=sensors, privileged=self.scene.privileged(self.sim), task=self.task)

    def reset(self, seed: int | None = None):
        self.sim.reset(self.seed if seed is None else seed)
        self.controller.reset(self.sim)
        self.model.reset()
        self.safety.reset()
        scene = f"{self.scene.describe()} {getattr(self.arm, 'placement', '')}".strip()
        self.prompt.reset(task=self.task, scene=scene, robot=self._robot_text(),
                          action_format=self.action_space.instructions())
        self.goals.clear()
        self._halt.clear()
        self.notes = []
        self.feedback: list[str] = []
        self.decisions = 0
        self.latencies: list[float] = []
        self.parse_errors = 0
        self.done_flag = False
        self._render_ui(force=True)

    def set_task(self, text: str | None) -> None:
        """Change the instruction, also in the middle of a run (natural-language control).

        An empty text goes back to the scene's own task. With any other text the scene's
        success check is switched off, because only the scene's own task has one; the run
        then ends when the model says done, on the limits, or when stopped."""
        text = (text or "").strip()
        new = text or self.scene.task
        if new == self.task:
            return
        self.task = new
        self.custom_task = new != self.scene.task
        if self.status.get("state") == "running":
            self.feedback.append(f"the operator changed the instruction to: {new}")

    def stop(self):
        self._stop.set()
        interrupt = getattr(self.model, "interrupt", None)
        if interrupt:
            interrupt()        # e.g. a human model waiting for a button press

    def halt(self):
        """Stop the motion now and forget what was queued; the run goes on."""
        if self.program:
            self.program.stop("the operator stopped it")
        clear = getattr(self.model, "clear", None)
        if clear:
            clear()
        self._halt.set()

    def pending(self) -> int:
        """Motions still to be finished, including button presses not looked at yet."""
        motions = len(self.goals) + int(self.controller.busy() or self._program_running())
        if not hasattr(self.model, "open_presses"):
            return motions
        # a press counts until its result was observed, so at 0 the live values are its result
        waiting = self.model.inbox.qsize()
        return waiting + max(motions, self.model.open_presses() - waiting)

    def _program_running(self) -> bool:
        return self.program is not None and self.program.busy()

    def _moving(self) -> bool:
        """Is the last decision still being carried out?"""
        return bool(self.goals) or self.controller.busy() or self._program_running()

    def close(self):
        """Release the renderer, viewer, camera, compute (e.g. an SSH tunnel) and code runner."""
        if self.action_space.runner:
            self.action_space.runner.close()
        self.perception.close()
        self.sim.close()
        self.compute.stop()

    def _render_ui(self, force=False):
        if not self.ui_cameras:
            return
        now = time.monotonic()
        if not force and now < self._next_ui:
            return
        frames = {}
        for cam in self.ui_cameras:
            if cam in self.perception.names:          # real camera: its newest frame
                img = self.perception.latest(cam)
                if img is None:
                    continue
            else:
                img = self.sim.render(cam, *self.ui_size)
            frames[cam] = _jpeg(img)
        self.ui_frames = frames
        # where rendering is slow (no GPU) the live view gets at most a quarter of the time
        after = time.monotonic()
        self._next_ui = max(now + 1.0 / self.ui_fps, after + 3 * (after - now))
        self._update_live()

    def _show_now(self):
        """Publish pictures and values of this very moment. The live view alone skips frames, and
        in sync mode nothing would replace an old picture while the operator decides."""
        if self.ui_cameras:
            self._render_ui(force=True)
        else:
            self._update_live()

    def _update_live(self):
        arms = {}
        for name, arm in self.sim.arms.items():
            p, _ = arm.tcp_pose()
            arms[name] = {"tcp_pos_m": [round(float(v), 3) for v in p],
                          "gripper": "closed" if arm.gripper_cmd() > 0.5 else "open",
                          "guides": self._guides(p)}
            for s in self.sensors:
                if "touching" in (r := s.read(arm)):
                    arms[name]["touching"] = r["touching"]
        # one arm: its values directly; several: under "arms", by name
        self.live = {"t": round(self.sim.time, 2),
                     **({"arms": arms} if self.sim.multi_arm else arms[""])}

    def _guides(self, tip) -> dict:
        """Drawing aids per simulated camera: where the gripper tip is, a cross with 5 cm arms
        on the table right below it, and which way +x, +y, +z point in that picture."""
        out = {}
        aspect = self.ui_size[0] / self.ui_size[1]
        for cam in self.ui_cameras:
            if cam in self.perception.names:
                continue
            at = self.sim.project(cam, tip, aspect)
            ground = np.array([tip[0], tip[1], 0.0])
            cross = [self.sim.project(cam, ground + d, aspect)
                     for d in ([0, 0, 0], [-0.05, 0, 0], [0.05, 0, 0], [0, -0.05, 0], [0, 0.05, 0])]
            ends = [self.sim.project(cam, np.asarray(tip) + d, aspect) for d in np.eye(3) * 0.05]
            if at and all(cross) and all(ends):
                out[cam] = {"tip": np.round(at, 4).tolist(), "cross": np.round(cross, 4).tolist(),
                            "axes": [np.round(np.subtract(e, at), 4).tolist() for e in ends]}
        return out

    def _record_video(self):
        cam = self.recorder.wants_frame(self.sim.time)
        if cam:
            self.recorder.frame(self.sim.time, {cam: self.sim.render(cam, 480, 360)})

    # ------------------------------------------------------------------ brain
    def think(self, obs: Observation) -> Decision:
        prompt = self.prompt.build(obs, self.feedback)
        self._last_prompt_text = prompt.turns[-1].text
        self.feedback = []
        t0 = self.think_start = time.monotonic()
        try:
            raw, usage = self.model.act(prompt, obs)
        except InterruptedError:
            return Decision(raw="", goals=[], error="stopped", latency=time.monotonic() - t0)
        except Exception as e:  # API down, refusal, timeout: robot holds still
            traceback.print_exc()
            return Decision(raw="", goals=[], error=f"model error: {e}", latency=time.monotonic() - t0)
        latency = time.monotonic() - t0
        self.prompt.record(raw)
        try:
            ref = self.controller.reference(self.sim)
            goals, done, thought = self.action_space.parse(raw, ref)
            return Decision(raw=raw, goals=goals, done=done, thought=thought, latency=latency, usage=usage)
        except Exception as e:
            self.parse_errors += 1
            self.feedback.append(f"your last reply could not be parsed ({e}); follow the reply format")
            return Decision(raw=raw, goals=[], error=f"parse error: {e}", latency=latency, usage=usage)

    def _apply(self, d: Decision, obs: Observation, prompt_text: str):
        self.decisions += 1
        self.latencies.append(d.latency)
        safe = []
        self.notes = []
        start = ref = self.controller.reference(self.sim)
        for g in d.goals:
            if isinstance(g, Program):      # its motions are filtered one by one while it runs
                continue
            g, notes = self.safety.filter_all(g, ref, self.sim)
            self.feedback += notes
            self.notes += notes
            if g is not None:
                safe.append(g)
                ref = g.advance(ref)
        with self._lock:
            if self.pipelined:
                self.goals.clear()      # newest decision wins
            self.goals.extend(safe)
        for g in d.goals:
            if isinstance(g, Program):
                self.program.start(g.code)
        self.done_flag = d.done
        entry = {"t": round(obs.t, 3), "latency": round(d.latency, 3), "thought": d.thought,
                 "raw": d.raw, "error": d.error, "n_goals": len(d.goals) if self.program else len(safe), "done": d.done,
                 "state": obs.state, "sensors": obs.sensors, "usage": d.usage,
                 "prompt_text": prompt_text}
        self.log.append(entry)
        self.recorder.decision(entry, obs.images)
        if d.error != "stopped":
            self._add_step(d, obs, start)

    # ------------------------------------------------------------------ reasoning window
    def _add_step(self, d: Decision, obs: Observation, start: dict):
        self._close_step()
        if hasattr(self.model, "submit"):      # whoever operates the page saw the page's pictures
            pics = dict(self.ui_frames)
        else:
            pics = {n: _jpeg(img) for n, img in obs.images.items()} if self.ui_cameras else {}
        self.steps.append({"id": next(_step_ids), "n": self.decisions, "t": round(obs.t, 2), "latency": round(d.latency, 2),
                           "thought": d.thought, "actions": _describe(d.goals, start), "notes": list(self.notes),
                           "error": d.error, "done": d.done, "output": None, "before": _tip(self.live), "after": None, "pics": pics})

    def _close_step(self):
        if self.steps and self.steps[-1]["after"] is None:
            self.steps[-1]["after"] = _tip(self.live)

    # ------------------------------------------------------------------ physics
    def _control_tick(self):
        dt = 1.0 / self.control_hz
        if (why := self.safety.guard(self.sim)):
            self._halt.set()
            if why not in self.feedback:
                self.feedback.append(why)
                self.notes = [*self.notes, why]
        with self._lock:
            if self._halt.is_set():
                self._halt.clear()
                self.goals.clear()
                self.controller.hold(self.sim)
                if self.program:
                    self.program.abort(why or "stopped")
            if not self.controller.busy() and self.goals:
                self.controller.set_goal(self.goals.popleft(), self.sim)
        if self.program and (ended := self.program.tick()):
            self._program_ended(ended)
        self.controller.update(self.sim, dt)
        self.sim.step(max(1, round(dt / self.sim.timestep)))
        self.scene.update(self.sim)

    def _program_ended(self, e) -> None:
        how = f"was stopped: {e.why}" if e.code is None else \
            "ended normally" if e.code == 0 else f"failed with exit code {e.code}"
        limits = "; ".join(self.program.notes)
        self.notes = self.notes + self.program.notes
        text = f"your program {how}" + (f" (safety layer: {limits})" if limits else "")
        self.feedback.append(f"{text}. It printed:\n{e.output.strip() or '(nothing)'}\n")
        if self.steps:
            self.steps[-1]["output"] = f"{text}\n{e.output.strip()}".strip()
            self.steps[-1]["notes"] = list(self.notes)

    def _finished(self) -> str | None:
        if self._stop.is_set():
            return "stopped"
        if self.stop_on_success and not self.custom_task and self.scene.success(self.sim):
            return "success"
        if self.done_flag and not self._moving():
            return "model_done"
        if self.sim.time >= self.max_time:
            return "time_limit"
        if self.decisions >= self.max_decisions and not self._moving():
            return "decision_limit"
        return None

    def run(self, seed: int | None = None, viewer: bool = False) -> dict:
        self._stop.clear()
        self.steps.clear()
        self.reset(seed)
        model_name = self.cfg["model"].get("model", self.cfg["model"]["type"])
        self.recorder.start(self.cfg, {"model": str(model_name)})
        if viewer:
            self.sim.launch_viewer()
        self.status = {"state": "running", "mode": self.mode}
        wall0 = time.monotonic()
        try:
            reason = self._run_sync(viewer) if self.mode == "sync" else self._run_realtime(viewer)
        finally:
            self.status = {"state": "idle"}
            self.think_start = None
            if self._program_running():
                self.program.finish()
                if self.steps:
                    self.steps[-1]["output"] = "the run ended before the program did"
        self._show_now()
        self._close_step()
        summary = {
            # success is only known for the scene's own task
            "reason": reason, "success": None if self.custom_task else self.scene.success(self.sim), "sim_time": round(self.sim.time, 2),
            "wall_time": round(time.monotonic() - wall0, 2), "decisions": self.decisions,
            "parse_errors": self.parse_errors,
            "mean_latency": round(float(np.mean(self.latencies)), 3) if self.latencies else None,
            "task": self.task, "system_prompt": self.prompt.system,
        }
        summary["run_dir"] = self.recorder.finish(summary)
        self.last_summary = summary
        return summary

    def _pace(self, wall0, sim0):
        # a program runs in real time, so the simulation must not race ahead of it
        factor = self.rt_factor if self.rt_factor > 0 else 1.0 if self._program_running() else 0
        if factor <= 0:
            return
        ahead = (self.sim.time - sim0) / factor - (time.monotonic() - wall0)
        if ahead > 0:
            time.sleep(ahead)

    def _viewer_ok(self, viewer):
        return not viewer or getattr(self.sim, "viewer_running", lambda: True)()

    def _run_sync(self, viewer):
        paced = viewer or self.ui_cameras
        while True:
            if (r := self._finished()):
                return r
            if not self._viewer_ok(viewer):
                return "viewer_closed"
            if not self._moving():
                obs = self.observe()
                self.status.update(thinking=True)
                d = self.think(obs)
                self.status.update(thinking=False)
                self._apply(d, obs, self._last_prompt_text)
                if not d.goals:
                    # nothing to execute: let a little sim time pass so time limits still work
                    for _ in range(int(self.control_hz * 0.2)):
                        self._control_tick()
                wall0, sim0 = time.monotonic(), self.sim.time
            self._control_tick()
            self._render_ui()
            self._record_video()
            self.sim.sync_viewer()
            if paced or self._program_running():
                self._pace(wall0, sim0)

    def _run_realtime(self, viewer):
        obs_req = threading.Event()
        obs_box: list[Observation] = []
        obs_ready = threading.Event()

        def brain():
            while not self._stop.is_set():
                obs_ready.clear()
                obs_req.set()
                if not obs_ready.wait(timeout=5):
                    continue
                obs = obs_box.pop()
                self.status.update(thinking=True)
                d = self.think(obs)
                self.status.update(thinking=False)
                if self._stop.is_set():
                    break
                self._apply(d, obs, self._last_prompt_text)
                if not self.pipelined:   # wait until the chunk has been executed
                    while self._moving() and not self._stop.is_set():
                        time.sleep(0.005)

        th = threading.Thread(target=brain, daemon=True)
        th.start()
        wall0, sim0 = time.monotonic(), self.sim.time
        try:
            while True:
                if (r := self._finished()):
                    return r
                if not self._viewer_ok(viewer):
                    return "viewer_closed"
                if obs_req.is_set():       # render on the physics thread (OpenGL context lives here)
                    obs_req.clear()
                    obs_box.append(self.observe())
                    obs_ready.set()
                self._control_tick()
                self._render_ui()
                self._record_video()
                self.sim.sync_viewer()
                self._pace(wall0, sim0)
        finally:
            self._stop.set()
            th.join(timeout=1)
