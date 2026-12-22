"""Real-camera perception, tested with a video file standing in for the camera."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


def _video(path: Path, n: int = 20, w: int = 160, h: int = 120) -> Path:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (w, h))
    assert vw.isOpened()
    for i in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[:, :, 2] = 200                       # BGR: red frame
        cv2.putText(img, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        vw.write(img)
    vw.release()
    return path


def test_video_file_as_camera(tmp_path):
    from skydive_plus.core.registry import build
    cam = build("perception", {"type": "webcam", "device": str(_video(tmp_path / "c.avi")),
                               "width": 160, "height": 120, "fps": 50})
    try:
        frames = cam.capture(sim=None)
        img = frames["webcam"]
        assert img.shape == (120, 160, 3) and img.dtype == np.uint8
        assert img[..., 0].mean() > 150 and img[..., 2].mean() < 60     # red in RGB order
        n0 = cam.frames_read
        time.sleep(0.6)                           # 20 frames at 50 fps: must loop
        assert cam.frames_read > max(n0, 20)
        assert cam.names == ["webcam"]
    finally:
        cam.close()


def test_missing_camera_raises(tmp_path):
    from skydive_plus.core.registry import build
    with pytest.raises(RuntimeError):
        build("perception", {"type": "webcam", "device": str(tmp_path / "nope.avi")})


def _assets_ok():
    from skydive_plus.assets import ASSET_DIR
    return (ASSET_DIR / "menagerie" / "franka_emika_panda" / "panda_nohand.xml").exists()


@pytest.mark.skipif(not (_assets_ok() or os.environ.get("SKYDIVE_REQUIRE_ASSETS")),
                    reason="robot models not downloaded")
def test_camera_reaches_model_and_ui(tmp_path):
    """The camera frame goes to the model next to a sim view, and the UI shows it live."""
    pytest.importorskip("mujoco")
    from skydive_plus.ui.server import App, make_handler
    from http.server import ThreadingHTTPServer
    import threading
    video = _video(tmp_path / "c.avi")
    app = App(None, ["perception=webcam", f"perception.device={video}", "perception.width=160",
                     "perception.height=120", "perception.also_sim_cameras=[front]",
                     "run.ui_cameras=[front]", "run.ui_fps=5", "run.realtime_factor=0",
                     f"recorder.root={tmp_path}", "recorder.video=false", "run.max_time=3"])
    assert app.ready.wait(60) and app.session is not None, app.error
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        state = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert "webcam" in state["cameras"]
        t0 = time.monotonic()
        img = None
        while time.monotonic() - t0 < 10:            # idle: the live view still updates
            try:
                img = urllib.request.urlopen(base + "/frame/webcam.jpg").read()
                break
            except urllib.error.HTTPError:
                time.sleep(0.1)
        assert img and img[:2] == b"\xff\xd8"
        app.cmds.put(("reset", 0))
        time.sleep(0.5)
        app.command("start", {})
        t0 = time.monotonic()
        while time.monotonic() - t0 < 60 and (app.busy.is_set() or not app.summary):
            time.sleep(0.1)
        run_dir = Path(app.summary["run_dir"])
        first = json.loads((run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert set(first["images"]) >= {"webcam", "front"}
        assert "webcam" in first["prompt_text"]
    finally:
        httpd.shutdown()
        app.shutdown()
