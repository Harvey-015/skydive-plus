"""End-to-end: MuJoCo + Franka + scripted baseline picks up the cube.

Needs MuJoCo and the robot models (`python scripts/fetch_assets.py`). Without them the
tests are skipped locally; CI sets SKYDIVE_REQUIRE_ASSETS=1 so they fail instead.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from skydive_plus.assets import ASSET_DIR

if not (ASSET_DIR / "menagerie" / "franka_emika_panda" / "panda_nohand.xml").exists():
    if os.environ.get("SKYDIVE_REQUIRE_ASSETS"):
        raise RuntimeError("robot models missing; run scripts/fetch_assets.py")
    pytest.skip("robot models not downloaded (scripts/fetch_assets.py)", allow_module_level=True)
pytest.importorskip("mujoco")

from skydive_plus.core.config import load_config  # noqa: E402
from skydive_plus.core.session import Session  # noqa: E402


def _session(tmp_path: Path, *overrides: str) -> Session:
    cfg = load_config(overrides=[f"recorder.root={tmp_path}", "recorder.video=false",
                                 "run.ui_cameras=[]", "run.realtime_factor=0",
                                 "run.max_time=30", *overrides])
    return Session(cfg)


def test_franka_scripted_pick_sync(tmp_path):
    s = _session(tmp_path)
    try:
        r = s.run(seed=0)
    finally:
        s.close()
    assert r["success"] and r["reason"] == "success"
    assert r["parse_errors"] == 0
    run_dir = Path(r["run_dir"])
    lines = (run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == r["decisions"] > 0
    first = json.loads(lines[0])
    assert first["images"] and (run_dir / first["images"]["front"]).exists()
    assert "Task:" in first["prompt_text"]
    sensors = [json.loads(line)["sensors"] for line in lines]
    assert len(sensors[0]["finger_forces_N"]) == 2              # one reading per finger
    assert any(x["touching"] for x in sensors)                  # the grasp is felt
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["success"]


def test_franka_scripted_pick_realtime(tmp_path):
    s = _session(tmp_path, "run.mode=realtime")
    try:
        r = s.run(seed=1)
    finally:
        s.close()
    assert r["success"], r


def test_episode_video_is_written(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    s = _session(tmp_path, "recorder.video=true", "recorder.video_fps=5", "run.max_time=3",
                 "run.stop_on_success=false")
    try:
        r = s.run(seed=0)
    finally:
        s.close()
    assert (Path(r["run_dir"]) / "video.mp4").stat().st_size > 0


# --- milestone 4: the same code with other arms, execution layers and action spaces ----

ARMS = {
    "ur5e": ["arm=ur5e"],
    "piper": ["arm=piper", "end_effector=piper_gripper", "scene=tabletop_pick_near",
              "model.lift_cm=12"],
}


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_other_arms_scripted_pick(tmp_path, arm):
    s = _session(tmp_path, *ARMS[arm])
    try:
        r = s.run(seed=0)
    finally:
        s.close()
    assert r["success"], r


def test_direct_controller_pick(tmp_path):
    """Pass-through execution layer: targets applied at once, no interpolation."""
    s = _session(tmp_path, "controller=direct")
    try:
        assert s.controller.interpolate is False
        r = s.run(seed=0)
    finally:
        s.close()
    assert r["success"], r


def test_joint_delta_moves_the_joints(tmp_path):
    """Joint-space action space + joint_position controller, fed by the human model."""
    s = _session(tmp_path, "model=panel", "action_space=joint_delta",
                 "controller=joint_position", "run.stop_on_success=false")
    try:
        s.reset(0)
        q0 = s.sim.arm_q()
        n = len(q0)
        step = [5.0] + [0.0] * (n - 1)
        for reply in (json.dumps({"actions": [{"joints": step, "duration": 0.5}]}),
                      json.dumps({"actions": [{"joints": step, "duration": 0.5}], "done": True})):
            s.model.submit(reply)
        r = s.run(seed=0)
        q1 = s.sim.arm_q()
    finally:
        s.close()
    assert r["reason"] == "model_done" and r["parse_errors"] == 0, r
    assert abs(np.degrees(q1[0] - q0[0]) - 10.0) < 1.0     # joint 1 turned by 2 x 5 degrees
    assert np.allclose(q1[1:], q0[1:], atol=0.05)


# --- milestone 6: more tasks, each solved by the scripted baseline; comparison table ----

@pytest.mark.parametrize("scene", ["tabletop_place", "tabletop_stack", "tabletop_sort", "tabletop_push"])
def test_more_tasks_scripted(tmp_path, scene):
    s = _session(tmp_path, f"scene={scene}", "run.max_time=60", "perception.cameras=[front]")
    try:
        r = s.run(seed=0)
        assert "plan" in s.scene.privileged(s.sim)
        assert s.scene.describe() and s.scene.task
    finally:
        s.close()
    assert r["success"], r


def test_bench_writes_table(tmp_path):
    from skydive_plus.cli import main
    rc = main(["bench", "--models", "scripted", "--scenes", "tabletop_pick", "--episodes", "1",
               "--out", str(tmp_path), f"recorder.root={tmp_path}", "recorder.video=false",
               "perception.cameras=[front]", "run.realtime_factor=0"])
    assert rc == 0
    md = next(tmp_path.glob("bench_*.md")).read_text(encoding="utf-8")
    assert "| scripted | tabletop_pick | 1/1 |" in md
    rows = json.loads(next(tmp_path.glob("bench_*.json")).read_text(encoding="utf-8"))
    assert rows[0]["success"] == 1
