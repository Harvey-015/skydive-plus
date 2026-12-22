"""The /thoughts page's data: what was seen, the stated reason, the action and its result."""
from __future__ import annotations

import urllib.request

from test_skydive_page import page, still  # noqa: F401  (fixture)
from test_ui import get, post, wait


def test_reasons_actions_and_results(page):  # noqa: F811
    app, base = page
    assert "模型思路".encode() in get(base, "/thoughts")
    assert get(base, "/api/thoughts")["steps"] == []
    post(base, "start")
    s = app.session
    assert wait(lambda: s.status.get("thinking"))
    assert get(base, "/api/thoughts")["thinking"] is not None
    z0 = s.sim.tcp_pose()[0][2]

    assert post(base, "command", {"text": "z-3 ; close # 方块在下面"})[0] == 200
    assert wait(lambda: (e := get(base, "/api/thoughts")["steps"]) and e[-1]["after"])
    (step,) = get(base, "/api/thoughts")["steps"]
    assert step["thought"] == "方块在下面" and step["n"] == 1
    assert step["actions"] == [{"move_cm": [0, 0, -3], "rotate_deg": 0},
                               {"move_cm": [0, 0, 0], "rotate_deg": 0, "gripper": "close"}]
    assert step["after"]["gripper"] == "closed" and abs(step["after"]["tcp_pos_m"][2] - (z0 - 0.03)) < 0.006
    assert set(step["pics"]) == {"front", "side", "gripper"}
    with urllib.request.urlopen(f"{base}/step/{step['id']}/front.jpg") as r:
        assert r.read()[:2] == b"\xff\xd8"

    # a reason alone moves nothing and goes with the next press only
    assert post(base, "command", {"text": "# 退回去"})[0] == 200
    assert get(base, "/api/thoughts")["reason"] == "退回去" and get(base, "/api/live")["pending"] == 0
    post(base, "panel", {"move": [0, 0, 2]})
    assert wait(lambda: len(s.steps) == 2) and still(base)
    post(base, "panel", {"gripper": "open"})
    assert wait(lambda: len(s.steps) == 3)
    post(base, "panel", {"rotate": 5, "thought": "对齐"})
    assert wait(lambda: len(s.steps) == 4)
    assert [e["thought"] for e in s.steps] == ["方块在下面", "退回去", "", "对齐"]

    post(base, "stop")
    assert wait(lambda: not get(base, "/api/thoughts")["running"])
    assert len(s.steps) == 4 and all(e["after"] for e in s.steps)      # stopping is not a step
    post(base, "start")
    assert wait(lambda: get(base, "/api/thoughts")["steps"] == [])     # a new run starts empty


def test_other_models_show_the_pictures_they_got(tmp_path):
    from skydive_plus.core.config import load_config
    from skydive_plus.core.session import Session
    s = Session(load_config(overrides=["run.max_decisions=2", "run.ui_cameras=[side]", "perception.cameras=[front]",
                                       "recorder.video=false", f"recorder.root={tmp_path}"]))
    try:
        s.run(0)
        assert len(s.steps) == 2
        assert all(e["thought"] and e["actions"] and e["after"] and list(e["pics"]) == ["front"] for e in s.steps)
    finally:
        s.close()
