from __future__ import annotations

import json
import math

import numpy as np

from ..core.registry import register
from .base import Model


def _quat_yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _wrap90(a):
    return (a + 45) % 90 - 45


@register("model", "scripted")
class ScriptedPicker(Model):
    """Oracle that cheats with ground truth. Not an LLM: it exists so the whole pipeline
    (prompt -> text -> parse -> safety -> control) can be tested with no API key, and as
    a baseline in evaluations. It writes the same JSON an LLM would (ee_delta, cm)."""

    def __init__(self, step_cm: float = 5.0, hover_cm: float = 8.0, lift_cm: float = 18.0,
                 grasp_depth_cm: float = 0.0):
        self.step, self.hover, self.lift, self.depth = step_cm, hover_cm, lift_cm, grasp_depth_cm
        self.reset()

    def reset(self):
        self.phase = "approach"
        self.lift_from = None
        self.step_i = 0
        self.step_start = None

    def _move(self, tcp, target, rotate=0.0, gripper="keep", dur=None):
        d = (np.asarray(target) - np.asarray(tcp)) * 100.0
        n = np.linalg.norm(d)
        if n > self.step:
            d = d * self.step / n
        dur = dur if dur is not None else max(0.3, min(n, self.step) / 10.0)
        return {"move": [round(float(v), 2) for v in d], "rotate": round(rotate, 1),
                "gripper": gripper, "duration": round(dur, 2)}

    def act(self, prompt, obs):
        p = obs.privileged
        if "tcp_pos_m" not in obs.state:
            return self._act_arms(obs)
        if p.get("plan"):
            return self._act_plan(obs)
        cube = np.asarray(p[p["target"] + "_pos"])
        tcp = np.asarray(obs.state["tcp_pos_m"])
        tcp_yaw = obs.state["tcp_yaw_deg"]
        rot = _wrap90(math.degrees(_quat_yaw(p["target_quat"])) - tcp_yaw)
        done = False
        grasp_z = cube[2] - self.depth / 100
        if self.phase == "approach":
            goal = cube + [0, 0, self.hover / 100]
            act = self._move(tcp, goal, rotate=rot, gripper="open")
            if np.linalg.norm(goal - tcp) < 0.01 and abs(rot) < 3:
                self.phase = "descend"
        elif self.phase == "descend":
            goal = np.array([cube[0], cube[1], grasp_z])
            act = self._move(tcp, goal, rotate=rot, dur=0.6)
            if np.linalg.norm(goal - tcp) < 0.006:
                self.phase = "grasp"
        elif self.phase == "grasp":
            act = {"move": [0, 0, 0], "rotate": 0, "gripper": "close", "duration": 0.8}
            self.phase = "lift"
            self.lift_from = tcp.copy()
        else:
            goal = self.lift_from + [0, 0, self.lift / 100]
            act = self._move(tcp, goal, gripper="close")
            done = bool(tcp[2] > goal[2] - 0.01)
        return json.dumps({"thought": self.phase, "actions": [act], "done": done}), {}

    # ------------------------------------------------------------ multi-step tasks
    def _act_plan(self, obs):
        """Follow the scene's plan: pick_place and push steps, one small move per turn."""
        p = obs.privileged
        plan = p["plan"]
        if self.step_i >= len(plan):
            return json.dumps({"thought": "all steps done", "actions": [], "done": True}), {}
        step = plan[self.step_i]
        tcp = np.asarray(obs.state["tcp_pos_m"])
        act, finished = (self._pick_place if step["op"] == "pick_place" else self._push)(step, p, tcp, obs)
        thought = f"step {self.step_i + 1}/{len(plan)} {step['op']} {step['obj']}: {self.phase}"
        if finished:
            self.step_i += 1
            self.phase = "approach"
        done = self.step_i >= len(plan) and finished
        return json.dumps({"thought": thought, "actions": [act], "done": done}), {}

    def _rot_to(self, quat_key, p, obs):
        return _wrap90(math.degrees(_quat_yaw(p[quat_key])) - obs.state["tcp_yaw_deg"])

    def _pick_place(self, step, p, tcp, obs):
        obj = np.asarray(p[step["obj"] + "_pos"])
        to = np.asarray(step["to"], float)
        hover = self.hover / 100
        ph = self.phase
        if ph == "approach":
            rot = self._rot_to(step["obj"] + "_quat", p, obs)
            goal = obj + [0, 0, hover]
            if np.linalg.norm(goal - tcp) < 0.01 and abs(rot) < 3:
                self.phase = "descend"
            return self._move(tcp, goal, rotate=rot, gripper="open"), False
        if ph == "descend":
            rot = self._rot_to(step["obj"] + "_quat", p, obs)
            goal = obj - [0, 0, self.depth / 100]
            if np.linalg.norm(goal - tcp) < 0.006:
                self.phase = "grasp"
            return self._move(tcp, goal, rotate=rot, dur=0.6), False
        if ph == "grasp":
            self.phase = "lift"
            return {"move": [0, 0, 0], "rotate": 0, "gripper": "close", "duration": 0.8}, False
        carry_z = to[2] + hover + 0.02          # fixed: the held cube rises with the tool
        if ph == "lift":
            goal = np.array([tcp[0], tcp[1], carry_z])
            if abs(goal[2] - tcp[2]) < 0.01:
                self.phase = "carry"
            return self._move(tcp, goal, gripper="close"), False
        if ph == "carry":
            rot = self._rot_to(step["align_to"] + "_quat", p, obs) if step.get("align_to") else 0.0
            goal = np.array([to[0], to[1], carry_z])
            if np.linalg.norm(goal - tcp) < 0.006 and abs(rot) < 3:
                self.phase = "lower"
            return self._move(tcp, goal, rotate=rot, gripper="close"), False
        if ph == "lower":
            # the cube hangs where it was grasped: bring the cube (not the tool) to the target
            goal = tcp + (to + [0, 0, 0.003] - obj)
            if np.linalg.norm(to + [0, 0, 0.003] - obj) < 0.005:
                self.phase = "release"
            return self._move(tcp, goal, gripper="close", dur=0.6), False
        if ph == "release":
            self.phase = "retreat"
            return {"move": [0, 0, 0], "rotate": 0, "gripper": "open", "duration": 0.8}, False
        goal = np.array([tcp[0], tcp[1], to[2] + hover])         # retreat
        return self._move(tcp, goal, gripper="open"), bool(tcp[2] > goal[2] - 0.01)

    def _push(self, step, p, tcp, obs):
        obj = np.asarray(p[step["obj"] + "_pos"])
        to = np.asarray(list(step["to"]) + [obj[2]], float)
        half = float(p.get("half", 0.02))
        d = to[:2] - obj[:2]
        dist = np.linalg.norm(d)
        u = np.append(d / max(dist, 1e-6), 0.0)
        behind = obj - u * (half + 0.035)
        low = obj[2] + 0.005                  # fingertips at the cube's middle
        hover = self.hover / 100
        ph = self.phase
        if ph in ("approach", "lower", "push") and dist < 0.008:
            self.phase = "retreat"
            ph = "retreat"
        if ph == "approach":
            goal = np.array([behind[0], behind[1], obj[2] + hover])
            if np.linalg.norm(goal - tcp) < 0.01:
                self.phase = "lower"
            return self._move(tcp, goal, gripper="close"), False
        if ph == "lower":
            goal = np.array([behind[0], behind[1], low])
            if np.linalg.norm(goal - tcp) < 0.008:
                self.phase = "push"
            return self._move(tcp, goal, gripper="close", dur=0.6), False
        if ph == "push":
            # off the line behind the cube (it turned or slid sideways): back off and re-approach
            rel = obj[:2] - tcp[:2]
            side = abs(rel[0] * u[1] - rel[1] * u[0])
            if side > 0.015 or np.dot(rel, u[:2]) < 0:
                self.phase = "backoff"
            goal = tcp + u * min(0.03, dist)
            goal[2] = low
            return self._move(tcp, goal, gripper="close", dur=0.6), False
        if ph == "backoff":
            goal = np.array([tcp[0], tcp[1], obj[2] + hover])
            if abs(goal[2] - tcp[2]) < 0.01:
                self.phase = "approach"
            return self._move(tcp, goal - u * 0.0, gripper="close"), False
        goal = np.array([tcp[0], tcp[1], obj[2] + hover])            # retreat
        return self._move(tcp, goal, gripper="close"), bool(tcp[2] > goal[2] - 0.01)

    # ------------------------------------------------------------ several arms
    def _act_arms(self, obs):
        """Follow the scene's plan for a robot with several arms. Each step says for some arms
        where the tool goes, and is finished when all of them are there:

        ``on`` an object (``along`` its long axis, ``up`` metres above it, ``turn`` degrees
        relative to it), ``by`` an offset from where the step began, ``to`` a point (with
        ``bring``: this object goes there, not the tool), and/or a ``gripper`` command."""
        p = obs.privileged
        plan = p.get("plan")
        if not plan or "op" in plan[0]:
            raise ValueError("with several arms the scripted baseline only solves the dual_* scenes")
        if self.step_i >= len(plan):
            return json.dumps({"thought": "all steps done", "actions": [], "done": True}), {}
        step = plan[self.step_i]
        if self.step_start is None:
            self.step_start = {n: np.asarray(s["tcp_pos_m"]) for n, s in obs.state.items()}
        action, there = {}, True
        for name, want in step.items():
            tcp = np.asarray(obs.state[name]["tcp_pos_m"])
            goal, yaw = self._arm_goal(want, p, tcp, self.step_start[name])
            rot = 0.0 if yaw is None else (yaw - obs.state[name]["tcp_yaw_deg"] + 180) % 360 - 180
            there = there and np.linalg.norm(goal - tcp) < 0.006 and abs(rot) < 3
            action[name] = self._move(tcp, goal, rotate=float(np.clip(rot, -30, 30)), gripper=want.get("gripper", "keep"))
        only_grip = all(set(want) == {"gripper"} for want in step.values())
        action["duration"] = 0.8 if only_grip else max(a["duration"] for a in action.values())
        for a in action.values():
            if isinstance(a, dict):
                del a["duration"]
        thought = f"step {self.step_i + 1}/{len(plan)}: {', '.join(step)}"
        if there:
            self.step_i += 1
            self.step_start = None
        return json.dumps({"thought": thought, "actions": [action], "done": self.step_i >= len(plan)}), {}

    @staticmethod
    def _arm_goal(want, p, tcp, start):
        """-> (tool position, absolute tool yaw in degrees or None to keep it)"""
        if "on" in want:
            yaw = _quat_yaw(p[want["on"] + "_quat"])
            axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            goal = np.asarray(p[want["on"] + "_pos"]) + want["along"] * axis + [0, 0, want["up"]]
            return goal, math.degrees(yaw) + want["turn"]
        if "bring" in want:
            return tcp + np.asarray(want["to"]) - np.asarray(p[want["bring"] + "_pos"]), want.get("yaw")
        if "to" in want:
            return np.asarray(want["to"], float), want.get("yaw")
        return start + want.get("by", np.zeros(3)), None
