"""Web UI: natural-language instruction reaches the prompt; panel buttons alone can pick."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from skydive_plus.assets import ASSET_DIR

if not (ASSET_DIR / "menagerie" / "franka_emika_panda" / "panda_nohand.xml").exists():
    if os.environ.get("SKYDIVE_REQUIRE_ASSETS"):
        raise RuntimeError("robot models missing; run scripts/fetch_assets.py")
    pytest.skip("robot models not downloaded (scripts/fetch_assets.py)", allow_module_level=True)
pytest.importorskip("mujoco")


@pytest.fixture
def ui(tmp_path):
    from skydive_plus.ui.server import App, make_handler
    app = App(None, ["model=panel", "run.realtime_factor=0", "run.ui_cameras=[front]", "run.ui_fps=2",
                     "run.max_time=60", f"recorder.root={tmp_path}"])
    assert app.ready.wait(60) and app.session is not None, app.error
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield app, base
    httpd.shutdown()
    app.shutdown()


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as r:
        body = r.read()
        return json.loads(body) if r.headers["Content-Type"].startswith("application/json") else body


def post(base, cmd, body=None):
    req = urllib.request.Request(base + "/api/" + cmd, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait(cond, timeout=30):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.1)
    return False


def waiting_for_press(base):
    s = get(base, "/api/state")
    return s["running"] and s["status"].get("thinking")


def press(base, n_before, **body):
    code, out = post(base, "panel", body)
    assert code == 200, out
    assert wait(lambda: get(base, "/api/state")["decisions"] > n_before)
    assert wait(lambda: waiting_for_press(base) or not get(base, "/api/state")["running"])


def test_page_and_frames(ui, tmp_path):
    _, base = ui
    assert b"skydive-plus" in get(base, "/")
    assert get(base, "/frame/front.jpg")[:2] == b"\xff\xd8"      # JPEG
    assert "model" in get(base, "/api/options")
    code, _ = post(base, "panel", {"move": [0, 0, 1]})
    assert code == 409                                              # not started yet


def test_instruction_reaches_prompt(ui):
    app, base = ui
    text = "把夹爪移到蓝色方块上方"
    assert post(base, "instruction", {"text": text})[0] == 200
    assert post(base, "start", {"mode": "sync"})[0] == 200
    assert wait(lambda: waiting_for_press(base))
    press(base, 0, move=[0, 0, 1])
    log = get(base, "/api/state")["log"]
    assert text in log[-1]["prompt_text"]
    # change it mid-run. The prompt the model is already working on keeps the old text;
    # the next one carries the new instruction and a note about the change.
    post(base, "instruction", {"text": "push the green cube to the right"})
    press(base, 1, move=[0, 0, -1])
    press(base, 2, move=[0, 0, 1])
    last = get(base, "/api/state")["log"][-1]["prompt_text"]
    assert "push the green cube to the right" in last and "changed the instruction" in last
    post(base, "stop")
    assert wait(lambda: not get(base, "/api/state")["running"])
    assert get(base, "/api/state")["summary"]["success"] is None   # custom task: no auto check


def test_panel_buttons_pick(ui):
    """Only button-sized presses (1/2/5/10 cm steps, ±15° turns, open/close)."""
    app, base = ui
    assert post(base, "start", {"mode": "sync"})[0] == 200
    assert wait(lambda: waiting_for_press(base))
    s = app.session
    n = 0

    def tcp():
        return np.asarray(get(base, "/api/state")["live"]["tcp_pos_m"])

    def go(target):
        nonlocal n
        for _ in range(60):
            d = (np.asarray(target) - tcp()) * 100
            if np.all(np.abs(d) < 0.6):
                return
            axis = int(np.argmax(np.abs(d)))
            step = max((v for v in (1, 2, 5, 10) if v <= abs(d[axis]) + 0.5), default=1)
            move = [0, 0, 0]
            move[axis] = step * np.sign(d[axis])
            press(base, n, move=move)
            n += 1
        raise AssertionError("did not reach target")

    def turn_to_cube():
        nonlocal n
        import math
        from skydive_plus.models.scripted import _quat_yaw, _wrap90
        for _ in range(6):
            p = s.scene.privileged(s.sim)
            _, R = s.sim.tcp_pose()          # no rendering here: OpenGL belongs to the worker thread
            tcp_yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            rot = _wrap90(math.degrees(_quat_yaw(p["target_quat"])) - tcp_yaw)
            if abs(rot) < 8:
                return
            press(base, n, rotate=15 if rot > 0 else -15)
            n += 1

    p = s.scene.privileged(s.sim)
    cube = np.asarray(p[p["target"] + "_pos"])
    press(base, n, gripper="open"); n += 1
    go(cube + [0, 0, 0.08])
    turn_to_cube()
    go(cube)
    press(base, n, gripper="close", duration=0.8); n += 1
    for _ in range(3):
        if not get(base, "/api/state")["running"]:
            break
        press(base, n, move=[0, 0, 10]); n += 1
    assert wait(lambda: not get(base, "/api/state")["running"])
    summary = get(base, "/api/state")["summary"]
    assert summary["success"] is True, summary
