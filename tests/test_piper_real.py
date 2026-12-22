"""Real-PiPER backend with the software stand-in driver: no hardware, no CAN."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from skydive_plus.core.registry import build


def test_sdk_driver_refuses_without_permission(monkeypatch):
    monkeypatch.delenv("SKYDIVE_ALLOW_REAL_ROBOT", raising=False)
    with pytest.raises(PermissionError):
        build("sim", {"type": "piper_real", "driver": "sdk"})


def test_unknown_driver():
    with pytest.raises(ValueError):
        build("sim", {"type": "piper_real", "driver": "nope"})


def test_fake_driver_limits_speed():
    from skydive_plus.sim.piper_real import FakePiperDriver
    d = FakePiperDriver(speed=1.0)
    d.command_q(np.ones(6))
    d.wait(0.1)
    assert np.allclose(d.read_q(), 0.1)


def _assets_ok():
    from skydive_plus.assets import ASSET_DIR
    return (ASSET_DIR / "menagerie" / "agilex_piper" / "piper.xml").exists()


needs_assets = pytest.mark.skipif(not (_assets_ok() or os.environ.get("SKYDIVE_REQUIRE_ASSETS")),
                                  reason="robot models not downloaded")


def _session(tmp_path, *ov):
    pytest.importorskip("mujoco")
    from skydive_plus.core.config import load_config
    from skydive_plus.core.session import Session
    return Session(load_config(overrides=[
        "sim=piper_real", "arm=piper", "end_effector=piper_gripper", "scene=tabletop_pick_near",
        "model=panel", f"recorder.root={tmp_path}", "recorder.video=false",
        "run.ui_cameras=[]", "run.realtime_factor=0", "run.max_time=10",
        "run.stop_on_success=false", *ov]))


@needs_assets
def test_ee_moves_reach_the_driver(tmp_path):
    s = _session(tmp_path)
    try:
        s.reset(0)
        drv = s.sim.driver
        assert np.allclose(drv.read_q(), np.clip(s.arm.home_q, *s.sim.arm_limits()), atol=1e-3)
        p0 = s.sim.tcp_pose()[0]
        n0 = len(drv.commands)
        s.model.submit(json.dumps({"actions": [{"move": [0, 0, -3], "duration": 1.0},
                                               {"move": [0, 0, 0], "gripper": "close", "duration": 0.5}],
                                   "done": True}))
        r = s.run(seed=0)
        p1 = s.sim.tcp_pose()[0]
        cmds = np.array(drv.commands[n0:])
    finally:
        s.close()
    assert r["reason"] == "model_done", r
    assert abs((p0[2] - p1[2]) - 0.03) < 0.006            # measured pose went down 3 cm
    steps = np.abs(np.diff(cmds, axis=0)).max()
    assert steps <= 0.6 * 0.01 + 1e-9                        # never faster than max_joint_speed
    assert drv.width_cmd == pytest.approx(0.0)               # gripper told to close
    lo, hi = np.radians([-150, 0, -170, -100, -70, -120]), np.radians([150, 180, 0, 100, 70, 120])
    assert np.all(cmds >= lo - 1e-9) and np.all(cmds <= hi + 1e-9)


@needs_assets
def test_targets_clipped_to_real_limits(tmp_path):
    s = _session(tmp_path)
    try:
        s.reset(0)
        s.sim.set_arm_targets(np.full(6, 10.0))
        lo, hi = s.sim.arm_limits()
        assert np.all(s.sim.arm_targets() <= hi) and hi[5] <= np.radians(120) + 1e-9
    finally:
        s.close()
