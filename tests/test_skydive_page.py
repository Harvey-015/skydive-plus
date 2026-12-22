"""The /skydive page's server side: commands move the arm, halt stops it, guides are right."""
from __future__ import annotations

import json
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from test_ui import get, post, wait       # also skips this file when the robot models are missing


@pytest.fixture
def page(tmp_path):
    from skydive_plus.ui.server import App, make_handler, skydive_preset
    app = App(None, skydive_preset(None) + ["run.ui_fps=2", "run.ui_size=[320,240]", "recorder.video=false",
                                      f"recorder.root={tmp_path}"])
    assert app.ready.wait(60) and app.session is not None, app.error
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield app, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    app.shutdown()


def still(base):
    return wait(lambda: (s := get(base, "/api/live"))["pending"] == 0 or not s["running"])


def test_pick_with_commands(page):
    app, base = page
    assert b"Robot arm control" in get(base, "/skydive")
    assert post(base, "command", {"text": "z-5"})[0] == 409            # not started
    assert post(base, "start")[0] == 200
    code, out = post(base, "command", {"text": "z-5; fly"})
    assert code == 400 and "fly" in out["error"] and get(base, "/api/live")["pending"] == 0

    s = app.session
    assert wait(lambda: s.status.get("thinking"))
    p = s.scene.privileged(s.sim)
    d = (np.asarray(p["red_cube_pos"]) - s.sim.tcp_pose()[0]) * 100
    w, _, _, z = p["target_quat"]
    yaw = np.degrees(2 * np.arctan2(z, w))
    assert post(base, "command", {"text": f"x{d[0]:+.1f} y{d[1]:+.1f} r{yaw:+.0f}; z{d[2] + 6:+.1f}; z-6; close"})[0] == 200
    assert still(base)
    live = get(base, "/api/live")
    assert live["live"]["gripper"] == "closed" and live["live"]["touching"] is True
    assert post(base, "command", {"text": "up 18"})[0] == 200
    assert wait(lambda: not get(base, "/api/live")["running"])
    assert get(base, "/api/live")["summary"] == {"reason": "success", "success": True}


def test_nothing_pending_means_the_values_are_up_to_date(page):
    """Between the end of a motion and the next look at the scene the live values are old."""
    app, base = page
    s = app.session
    seen, observe = [], s.observe

    def slow_observe():
        end = time.monotonic() + 0.4
        while time.monotonic() < end:
            seen.append(s.pending())
            time.sleep(0.01)
        return observe()

    post(base, "start")
    assert wait(lambda: s.status.get("thinking"))
    s.observe = slow_observe
    post(base, "command", {"text": "z-3"})
    assert wait(lambda: seen and s.status.get("thinking"))
    assert min(seen) == 1 and s.pending() == 0


def test_halt_stops_and_forgets(page):
    app, base = page
    post(base, "start")
    s = app.session
    assert wait(lambda: s.status.get("thinking"))
    z0 = s.sim.tcp_pose()[0][2]
    post(base, "command", {"text": "z-10"})
    post(base, "command", {"text": "z-10; z-10"})
    assert wait(lambda: s.sim.tcp_pose()[0][2] < z0 - 0.03)
    assert post(base, "command", {"text": "stop"})[0] == 200
    assert wait(lambda: get(base, "/api/live")["pending"] == 0, 5)
    t = s.sim.time
    assert wait(lambda: s.sim.time > t + 0.5)
    z1 = s.sim.tcp_pose()[0][2]
    t = s.sim.time
    assert wait(lambda: s.sim.time > t + 1.0)
    assert abs(s.sim.tcp_pose()[0][2] - z1) < 0.002 and z1 > z0 - 0.15
    assert get(base, "/api/live")["running"] is True                   # still ready for commands
    post(base, "command", {"text": "z+2"})
    assert wait(lambda: s.sim.tcp_pose()[0][2] > z1 + 0.015)


def test_guides_match_the_pictures(tmp_path):
    """The projected position of the red cube is red in every camera that can see it."""
    from skydive_plus.core.config import load_config
    from skydive_plus.core.session import Session
    from skydive_plus.core.types import EEGoal
    s = Session(load_config(overrides=["run.ui_cameras=[front,side,gripper]", f"recorder.root={tmp_path}"]))
    try:
        s.reset(0)
        cube = np.asarray(s.scene.privileged(s.sim)["red_cube_pos"])
        s.controller.set_goal(EEGoal(pos=cube + [0, 0, 0.09], yaw=0.0, duration=1.5), s.sim)
        for _ in range(250):
            s._control_tick()
        for cam in ("front", "side", "gripper"):
            u, v = s.sim.project(cam, cube, 4 / 3)
            r, g, b = s.sim.render(cam, 640, 480)[int(v * 480), int(u * 640)].astype(int)
            assert r > 2 * g and r > 2 * b, (cam, u, v, r, g, b)
        s._update_live()
        g = s.live["guides"]
        assert set(g) == {"front", "side", "gripper"}
        assert g["front"]["axes"][2][1] < 0 and g["side"]["axes"][0][0] > 0      # +z up, +x right
    finally:
        s.close()


@pytest.mark.parametrize("config, mode", [("default", "sync"), ("default", "realtime"), ("aloha", "sync")])
def test_the_pictures_show_the_result_of_the_last_action(tmp_path, config, mode):
    """In sync mode the world stands still while the operator looks, so an old picture would stay."""
    from skydive_plus.assets import ASSET_DIR
    from skydive_plus.core.config import CONFIG_DIR, load_config
    from skydive_plus.core.session import Session, _jpeg
    if config == "aloha" and not (ASSET_DIR / "menagerie" / "aloha" / "aloha.xml").exists():
        pytest.skip("run scripts/fetch_assets.py first")
    # so few live frames that none falls at the end of the motion by chance
    s = Session(load_config(CONFIG_DIR / f"{config}.yaml", [
        "model=panel", f"run.mode={mode}", "run.max_decisions=2", "run.ui_fps=0.01", "run.ui_cameras=[front]",
        "run.ui_size=[320,240]", "recorder.video=false", f"recorder.root={tmp_path}"]))
    looks, observe = [], s.observe

    def shown_and_real():
        return s.ui_frames["front"], _jpeg(s.sim.render("front", 320, 240))

    def checked_observe():
        obs = observe()
        looks.append(shown_and_real())
        return obs

    s.observe = checked_observe
    act = {"move": [0, 0, -5], "duration": 0.5}
    if s.sim.multi_arm:
        act = {"left": act, "duration": 0.5}
    try:
        s.model.submit(json.dumps({"actions": [act]}))
        s.model.submit(json.dumps({"actions": [act], "done": True}))
        s.run()
        looks.append(shown_and_real())                  # and after the run
        assert len({real for _, real in looks}) == 3    # the arm did move each time
        assert all(shown == real for shown, real in looks)
    finally:
        s.close()
