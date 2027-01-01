"""The real thing: ROS 2 programs in the Docker container.

Skipped without the image (`docker build -t skydive-ros2 skydive_plus/code_runners/ros2_image`);
CI sets SKYDIVE_REQUIRE_ROS2=1 so that they must run there."""
import os
import subprocess
import time

import pytest

from skydive_plus.assets import ASSET_DIR
from skydive_plus.code_runners import Exit, MoveRequest
from skydive_plus.core.registry import build


def _have_image() -> bool:
    try:
        return subprocess.run(["docker", "image", "inspect", "skydive-ros2"], capture_output=True,
                              timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


if not os.environ.get("SKYDIVE_REQUIRE_ROS2") and not _have_image():
    pytest.skip("Docker image skydive-ros2 not built", allow_module_level=True)


@pytest.fixture(scope="module")
def runner():
    r = build("code_runner", {"type": "ros2", "timeout": 8})
    r.start([""], ["top"])
    yield r
    r.close()
    left = subprocess.run(["docker", "ps", "-q", "--filter", f"name={r.name}"], capture_output=True, text=True)
    assert left.stdout == ""


def _program(runner, code, on_event=None, limit=40) -> Exit:
    runner.run(code)
    end = time.monotonic() + limit
    while time.monotonic() < end:
        for e in runner.poll():
            if isinstance(e, Exit):
                return e
            if on_event:
                on_event(e)
        time.sleep(0.01)
    raise AssertionError("the program did not end")


def test_errors_come_back(runner):
    e = _program(runner, "print('hello')\n1 / 0\n")
    assert e.code == 1 and "hello" in e.output and "ZeroDivisionError" in e.output


def test_program_is_isolated(runner):
    e = _program(runner, """
import os, socket
print("uid", os.getuid())
for name, act in {
    "internet": lambda: socket.create_connection(("1.1.1.1", 443), timeout=2),
    "write": lambda: open("/opt/x", "w"),
    "home": lambda: os.listdir("/home/user/skydive-plus")}.items():
    try:
        act(); print(name, "POSSIBLE")
    except OSError as e:
        print(name, "refused")
print(sorted(os.listdir("/sys/class/net")))
""")
    assert e.code == 0 and "POSSIBLE" not in e.output and "uid 1000" in e.output
    assert "eth" not in e.output


def test_endless_program_is_stopped_with_its_children(runner):
    t0 = time.monotonic()
    e = _program(runner, "import subprocess\nsubprocess.Popen(['sleep', '999'], start_new_session=True)\n"
                         "print('x' * 9000)\nwhile True: pass\n")
    assert e.code is None and "longer than 8 seconds" in e.why and time.monotonic() - t0 < 13
    assert len(e.output) < 4100
    e = _program(runner, "import os\nprint([open(f'/proc/{p}/comm').read() for p in os.listdir('/proc') if p.isdigit()])")
    assert "sleep" not in e.output


def test_program_that_kills_the_bridge(runner):
    e = _program(runner, "import os\nos.kill(os.getppid(), 9)\n")
    assert e.code is None and "container ended" in e.why
    assert _program(runner, "print('again')").output.strip() == "again"      # a new container


def test_move_request_and_answer(runner):
    asked = []

    def on_event(e):
        asked.append(e)
        runner.answer(e.id, False, "target clipped to workspace", pos=[0.1, 0.2, 0.3])

    skeleton = runner.instructions().split("```python\n")[1].split("```")[0]
    main = ("rclpy.init()\nr = Robot().move(0.5, 0, 0.25, rotate_deg=10)\n"
            "print(r.success, r.message, r.position.z)\n")
    e = _program(runner, skeleton.split("rclpy.init()")[0] + main, on_event)
    assert e.code == 0, e.output
    (m,) = asked
    assert m == MoveRequest(m.id, "", [0.5, 0.0, 0.25], 10.0, 0.0)
    assert "False target clipped to workspace 0.3" in e.output


def test_missing_image_says_how_to_build():
    with pytest.raises(RuntimeError, match="docker build -t no-such-image"):
        build("code_runner", {"type": "ros2", "image": "no-such-image"}).start([""], [])


def test_example_program_picks_the_cube_from_the_picture(tmp_path):
    if not (ASSET_DIR / "menagerie" / "franka_emika_panda").exists() and not os.environ.get("SKYDIVE_REQUIRE_ASSETS"):
        pytest.skip("robot models not downloaded (scripts/fetch_assets.py)")
    from skydive_plus.core.config import load_config
    from skydive_plus.core.session import Session
    s = Session(load_config(overrides=[
        "action_space=ros2_code", "model=program_file", "perception.cameras=[front,top]",
        f"recorder.root={tmp_path.as_posix()}", "recorder.video=false", "run.ui_cameras=[]"]))
    try:
        r = s.run(seed=0)
    finally:
        s.close()
    assert r["success"], list(s.log)[-1]


def test_two_arms_have_their_own_names():
    r = build("code_runner", {"type": "ros2", "timeout": 20})
    r.start(["left", "right"], [])
    asked = []

    def on_event(e):
        asked.append(e.arm)
        r.answer(e.id, True, "ok", pos=[0, 0, 0])

    try:
        skeleton = r.instructions().split("```python\n")[1].split("rclpy.init()")[0]
        e = _program(r, skeleton + "rclpy.init()\nfor a in ('/right', '/left'): Robot(a).move(0.5, 0, 0.2)\n", on_event)
    finally:
        r.close()
    assert e.code == 0 and asked == ["right", "left"], e.output
