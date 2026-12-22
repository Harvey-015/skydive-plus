"""Robots with two arms: ALOHA 2 solves both dual-arm tasks, the arms stop before they
collide, and a pair of other arms works with the same code."""
from __future__ import annotations

import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from skydive_plus.assets import ASSET_DIR

if not (ASSET_DIR / "menagerie" / "aloha" / "aloha.xml").exists():
    if os.environ.get("SKYDIVE_REQUIRE_ASSETS"):
        raise RuntimeError("robot models missing; run scripts/fetch_assets.py")
    pytest.skip("robot models not downloaded (scripts/fetch_assets.py)", allow_module_level=True)
pytest.importorskip("mujoco")

from skydive_plus.core.config import CONFIG_DIR, load_config  # noqa: E402
from skydive_plus.core.session import Session  # noqa: E402
from skydive_plus.core.types import EEGoal, MultiGoal  # noqa: E402

ALOHA = CONFIG_DIR / "aloha.yaml"


def _session(tmp_path: Path, *overrides: str, config=ALOHA) -> Session:
    return Session(load_config(config, [f"recorder.root={tmp_path}", "recorder.video=false", "run.ui_cameras=[]",
                                        "run.realtime_factor=0", "perception.cameras=[]", *overrides]))


def _run_goals(s: Session, goals: dict, seconds: float):
    s.controller.set_goal(MultiGoal(goals=goals), s.sim)
    for _ in range(int(seconds * s.control_hz)):
        s._control_tick()


def _tip(s, arm):
    return s.sim.arms[arm].tcp_pose()[0]


@pytest.mark.parametrize("scene", ["dual_handover", "dual_lift"])
def test_scripted_solves_dual_tasks(tmp_path, scene):
    s = _session(tmp_path, f"scene={scene}", "perception.cameras=[gripper]", "run.max_decisions=80")
    try:
        r = s.run(seed=0)
    finally:
        s.close()
    assert r["success"] and r["parse_errors"] == 0, r
    first = json.loads((Path(r["run_dir"]) / "decisions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(first["images"]) == {"gripper_left", "gripper_right"}      # both wrist cameras
    assert set(first["state"]) == set(first["sensors"]) == {"left", "right"}
    assert not first["sensors"]["left"]["touching"]                       # starts with open fingers


def test_putting_the_bar_down_without_a_handover_is_no_success(tmp_path):
    s = _session(tmp_path)
    try:
        s.reset(0)
        s.sim.set_free_body_pose("bar", [*s.scene.zone, s.scene.half])
        s._control_tick()
        assert not s.scene.success(s.sim)
        s.scene.handed = True
        assert s.scene.success(s.sim)
    finally:
        s.close()


def test_one_arm_moves_or_both_at_once(tmp_path):
    s = _session(tmp_path)
    try:
        s.reset(0)
        _run_goals(s, {}, 2)                       # let the arms settle under their weight
        left, right = _tip(s, "left"), _tip(s, "right")
        ref = s.controller.reference(s.sim)
        goals, _, _ = s.action_space.parse(json.dumps({"actions": [
            {"left": {"move": [0, -5, 0]}, "duration": 0.5},
            {"left": {"move": [0, 0, 3]}, "right": {"move": [4, 0, 0], "gripper": "close"}, "duration": 0.5}]}), ref)
        _run_goals(s, goals[0].goals, 2)
        assert np.allclose(_tip(s, "left") - left, [0, -0.05, 0], atol=0.004)
        assert np.allclose(_tip(s, "right"), right, atol=0.002)
        _run_goals(s, goals[1].goals, 2)
        assert np.allclose(_tip(s, "left") - left, [0, -0.05, 0.03], atol=0.004)
        assert np.allclose(_tip(s, "right") - right, [0.04, 0, 0], atol=0.004)
        assert s.sim.arms["right"].gripper_cmd() == 1 and s.sim.arms["left"].gripper_cmd() == 0
    finally:
        s.close()


def test_arms_stop_before_they_collide(tmp_path):
    s = _session(tmp_path)
    try:
        s.reset(0)
        towards = {"left": EEGoal(pos=np.array([0.48, -0.06, 0.2]), yaw=0.0, duration=1.2),
                   "right": EEGoal(pos=np.array([0.48, 0.06, 0.2]), yaw=0.0, duration=1.2)}
        s.goals.append(MultiGoal(goals=towards))
        s.goals.append(MultiGoal(goals=towards))
        gaps = []
        for _ in range(300):
            s._control_tick()
            gaps.append(s.sim.arm_distance(1.0))
        assert 0.005 < min(gaps) < 0.08, min(gaps)       # the commanded points are only 12 cm apart
        assert not s.goals and any("too close" in f for f in s.feedback)
        # and they can be moved apart again
        ref = s.controller.reference(s.sim)
        _run_goals(s, {"left": EEGoal(pos=ref["left"]["pos"] + [0, 0.1, 0], yaw=0.0, duration=0.6)}, 1.5)
        assert s.sim.arm_distance(1.0) > min(gaps) + 0.05
    finally:
        s.close()


def test_two_other_arms_need_only_a_config(tmp_path):
    """Nothing is tied to ALOHA: a pair of PiPERs from the single-arm PiPER config."""
    cfg = load_config(ALOHA, ["end_effector=piper_gripper", f"recorder.root={tmp_path}", "recorder.video=false",
                              "run.ui_cameras=[]", "perception.cameras=[gripper]"])
    piper = load_config(None, ["arm=piper"])["arm"]
    piper.pop("type")
    cfg["arm"] = {"type": "multi", "common": piper, "description": "two PiPERs",
                  "arms": {"left": {"base_pos": [0, 0.25, 0]}, "right": {"base_pos": [0, -0.25, 0]}}}
    s = Session(cfg)
    try:
        s.reset(0)
        assert "(0, 0.25, 0)" in s.prompt.system
        assert set(s.observe().images) == {"gripper_left", "gripper_right"}
        left, right = _tip(s, "left"), _tip(s, "right")
        assert left[1] - right[1] == pytest.approx(0.5, abs=1e-3)
        ref = s.controller.reference(s.sim)
        _run_goals(s, {n: EEGoal(pos=ref[n]["pos"] + [0, 0, 0.04], yaw=0.0, duration=0.8) for n in ref}, 2.5)
        up = _tip(s, "left") - left
        assert up[2] > 0.015                       # PiPER's weak servos lag, also as a single arm
        assert np.allclose(_tip(s, "right") - right, up, atol=1e-3)
    finally:
        s.close()


def test_scene_for_two_arms_refuses_one(tmp_path):
    s = _session(tmp_path, "scene=dual_lift", config=None)
    try:
        with pytest.raises(ValueError, match="left and a right arm"):
            s.reset(0)
    finally:
        s.close()


def test_pages_drive_each_arm(tmp_path):
    from test_ui import get, post, wait
    from skydive_plus.ui.server import App, make_handler, skydive_preset
    preset = skydive_preset(str(ALOHA))
    assert not any("ui_cameras" in o for o in preset)          # the config's own cameras stay
    app = App(str(ALOHA), preset + ["run.ui_fps=2", "run.ui_size=[320,240]", "recorder.video=false",
                                    f"recorder.root={tmp_path}"])
    assert app.ready.wait(60) and app.session is not None, app.error
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    s = app.session

    def tips():
        return {n: np.array(a["tcp_pos_m"]) for n, a in get(base, "/api/live")["live"]["arms"].items()}

    def moved(cmd, body, arms, delta):
        before = {n: r["pos"].copy() for n, r in s.controller.reference(s.sim).items()}
        n = len(s.steps)
        assert post(base, cmd, body)[0] == 200
        assert wait(lambda: len(s.steps) > n and get(base, "/api/live")["pending"] == 0)
        after = s.controller.reference(s.sim)
        for name in before:
            want = delta if name in arms else [0, 0, 0]
            assert np.allclose(after[name]["pos"] - before[name], want, atol=1e-4), (name, after, before)

    try:
        assert get(base, "/api/live")["cameras"] == ["front", "top", "gripper_left", "gripper_right"]
        assert get(base, "/frame/gripper_right.jpg")[:2] == b"\xff\xd8"
        assert set(tips()) == {"left", "right"}
        post(base, "start")
        assert wait(lambda: s.status.get("thinking"))
        assert post(base, "panel", {"move": [0, 0, 2]})[0] == 400          # which arm?
        assert post(base, "command", {"text": "z+2"})[0] == 400
        moved("panel", {"arm": "right", "move": [0, 0, 2]}, ["right"], [0, 0, 0.02])
        moved("panel", {"arm": "both", "move": [2, 0, 0]}, ["left", "right"], [0.02, 0, 0])
        moved("command", {"arm": "right", "text": "left: y-3"}, ["left"], [0, -0.03, 0])
        moved("command", {"arm": "right", "text": "x-1"}, ["right"], [-0.01, 0, 0])
        assert list(app.thoughts()["steps"][-1]["actions"][0]["arms"]) == ["right"]
        assert set(app.thoughts()["steps"][-1]["after"]["arms"]) == {"left", "right"}
    finally:
        httpd.shutdown()
        app.shutdown()
