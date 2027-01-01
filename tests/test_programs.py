"""Programs written by a model: reply format, and what the platform does with a program's requests.
No Docker here: a fake runner plays the program."""
import os
import time

import numpy as np
import pytest

from skydive_plus.action_spaces import ParseError
from skydive_plus.assets import ASSET_DIR
from skydive_plus.code_runners import Cancel, CodeRunner, Exit, GripperRequest, MoveRequest
from skydive_plus.core.config import load_config
from skydive_plus.core.program import quat_xyzw
from skydive_plus.core.registry import build
from skydive_plus.core.types import Program

HERE = "tests.test_programs:FakeRunner" if __name__.startswith("tests.") else f"{__name__}:FakeRunner"


class FakeRunner(CodeRunner):
    """``script`` is a list of requests; each is sent when the one before it was answered
    (a tuple of requests is sent at once). Then the program exits."""
    script: list = []

    def __init__(self):
        self.answers, self.events, self.programs, self.stopped = {}, [], [], []
        self.images, self.closed, self.states = [], False, 0

    def start(self, arms, cameras):
        self.arms, self.cameras = arms, cameras

    def instructions(self):
        return "FAKE INTERFACE"

    def run(self, code):
        self.programs.append(code)
        self.left, self.open = list(self.script), set()

    def poll(self):
        out, self.events = self.events, []
        if self.programs and not self.open and not out and self.left is not None:
            if self.left:
                group = self.left.pop(0)
                group = group if isinstance(group, tuple) else (group,)
                self.open = {r.id for r in group if not isinstance(r, Cancel)}
                out = list(group)
            else:
                self.left = None
                out = [Exit(0, "all done")]
        return out

    def answer(self, request, success, message, **values):
        self.answers[request] = (success, message, values)
        self.open.discard(request)

    def stop(self, why):
        self.stopped.append(why)
        self.left = None
        self.events = [Exit(None, "", why)]

    def publish_state(self, t, arms):
        self.states += 1

    def cameras_wanted(self):
        return ["top"]

    def publish_image(self, t, camera, image, view):
        self.images.append((camera, image, view))

    def close(self):
        self.closed = True


def _space():
    return build("action_space", {"type": "program", "runner": {"type": HERE}})


def test_reply_with_one_program():
    (p,), done, thought = _space().parse("I go up.\n```python\nprint(1)\n```", {})
    assert isinstance(p, Program) and p.code == "print(1)\n"
    assert not done and thought == "I go up."


def test_done_and_pasted_program():
    assert _space().parse("The cube is up.\nDONE", {}) == ([], True, "The cube is up.")
    (p,), _, _ = _space().parse("import rclpy\nrclpy.init()\n", {})
    assert p.code.startswith("import rclpy")


@pytest.mark.parametrize("text", ["I am done soon", "```python\na\n```\n```python\nb\n```", '{"actions": []}'])
def test_bad_replies_are_refused(text):
    with pytest.raises(ParseError):
        _space().parse(text, {})


def test_program_file_model(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("print('é')\n", encoding="utf-8")
    m = build("model", {"type": "program_file", "files": [str(f)]})
    (p,), _, thought = _space().parse(m.act(None, None)[0], {})
    assert "print('é')" in p.code and thought == "a.py"
    assert m.act(None, None)[0] == "DONE"
    m.reset()
    assert "print" in m.act(None, None)[0]


def test_quaternion_matches_mujoco():
    mujoco = pytest.importorskip("mujoco")
    rng = np.random.default_rng(0)
    for q in [*rng.normal(size=(20, 4)), [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]]:
        q, R = np.asarray(q, float) / np.linalg.norm(q), np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        x, y, z, w = quat_xyzw(R.reshape(3, 3))
        assert abs(np.dot([w, x, y, z], q)) == pytest.approx(1, abs=1e-9)


# ---------------------------------------------------------------------- in the simulation
needs_sim = pytest.mark.skipif(
    not (ASSET_DIR / "menagerie" / "franka_emika_panda").exists() and not os.environ.get("SKYDIVE_REQUIRE_ASSETS"),
    reason="robot models not downloaded (scripts/fetch_assets.py)")


def _run(tmp_path, monkeypatch, script, *overrides, config=None, during=None):
    """One program with these requests -> (session, runner, summary)."""
    from skydive_plus.core.session import Session
    monkeypatch.setattr(FakeRunner, "script", script)
    monkeypatch.setattr(time, "sleep", lambda s: None)        # programs are paced in real time
    f = tmp_path / "p.py"
    f.write_text("pass\n")
    cfg = load_config(config, [
        "action_space=ros2_code", f"action_space.runner={{type: '{HERE}'}}", "model=program_file",
        f"model.files=['{f.as_posix()}']", f"recorder.root={tmp_path.as_posix()}", "recorder.video=false",
        "run.ui_cameras=[]", "run.max_time=30", *overrides])
    s = Session(cfg)
    try:
        if during:
            during(s)
        return s, s.action_space.runner, s.run(seed=0)
    finally:
        s.close()


@needs_sim
def test_program_moves_the_arm_and_reports_back(tmp_path, monkeypatch):
    s, runner, r = _run(tmp_path, monkeypatch, [
        MoveRequest(1, "", [0.5, 0.1, 0.3]), GripperRequest(2, "", True)], "perception.cameras=[top]")
    ok, _, values = runner.answers[1]
    assert ok and np.allclose(values["pos"], [0.5, 0.1, 0.3], atol=0.01)
    assert runner.answers[2] == (True, "ok", {"touching": False})
    assert r["reason"] == "model_done" and r["decisions"] == 2
    assert "ended normally" in s.log[-1]["prompt_text"] and "all done" in s.log[-1]["prompt_text"]
    assert "FAKE INTERFACE" in r["system_prompt"] and "writing programs" in r["system_prompt"]
    assert "all done" in s.steps[0]["output"] and runner.states > 10 and runner.closed
    camera, image, view = runner.images[0]
    assert camera == "top" and image.shape == (240, 320, 3)
    assert view["pos"] == pytest.approx([0.5, 0, 1.3]) and view["fovy_deg"] == pytest.approx(45)
    # the optical axis of the camera above the table points down
    x, y, z, w = view["quat"]
    assert 1 - 2 * (x * x + y * y) == pytest.approx(-1)


@needs_sim
def test_requests_cannot_leave_the_workspace_or_be_too_fast(tmp_path, monkeypatch):
    seen = []

    def watch(s):
        step = s.controller.set_goal
        s.controller.set_goal = lambda g, sim: (seen.append((s.controller.pos.copy(), g)), step(g, sim))

    _, runner, _ = _run(tmp_path, monkeypatch, [
        MoveRequest(1, "", [0.5, 0.0, -0.5], duration=0.01),
        MoveRequest(2, "", [float("nan"), 0, 0]),
        MoveRequest(3, "", [1e9, 0, 0.3]),
        MoveRequest(4, "nobody", [0.5, 0, 0.3])], during=watch)
    assert not any(ok for ok, *_ in runner.answers.values()) and len(runner.answers) == 4
    assert "workspace" in runner.answers[1][1] and "finite" in runner.answers[2][1]
    assert "nobody" in runner.answers[4][1]
    for start, g in seen:
        assert np.all(g.pos >= [0.15, -0.45, 0.005]) and np.all(g.pos <= [0.75, 0.45, 0.60])
        assert np.linalg.norm(g.pos - start) / g.duration <= 0.30 + 1e-6


@needs_sim
def test_cancelled_move_stops(tmp_path, monkeypatch):
    _, runner, _ = _run(tmp_path, monkeypatch, [
        (MoveRequest(1, "", [0.5, 0.3, 0.3]), Cancel(1)), MoveRequest(2, "", [0.5, 0.0, 0.4])])
    assert runner.answers[1][:2] == (False, "cancelled")
    assert runner.answers[2][0]


@needs_sim
def test_halt_stops_the_program_and_the_run_goes_on(tmp_path, monkeypatch):
    def halt_later(s):
        tick = s.program.tick

        def halting():
            if s.sim.time > 0.5 and not s.action_space.runner.stopped:
                s.halt()
            return tick()
        s.program.tick = halting

    s, runner, r = _run(tmp_path, monkeypatch, [MoveRequest(1, "", [0.5, 0.4, 0.1], duration=20)],
                        during=halt_later)
    assert runner.stopped == ["the operator stopped it"] and not runner.answers[1][0]
    assert r["reason"] == "model_done" and r["sim_time"] < 3
    assert "the operator stopped it" in s.log[-1]["prompt_text"]


@needs_sim
def test_end_of_run_stops_the_program(tmp_path, monkeypatch):
    s, runner, r = _run(tmp_path, monkeypatch, [MoveRequest(1, "", [0.5, 0.4, 0.1], duration=20)],
                        "run.max_time=1")
    assert r["reason"] == "time_limit" and runner.stopped == ["the run ended"]
    assert not s.program.busy() and "before the program did" in s.steps[-1]["output"]


@needs_sim
def test_two_arms_move_at_the_same_time(tmp_path, monkeypatch):
    s, runner, r = _run(tmp_path, monkeypatch, [
        (MoveRequest(1, "left", [0.5, 0.25, 0.25], duration=2), MoveRequest(2, "right", [0.5, -0.25, 0.25], duration=2))],
        config="configs/aloha.yaml")
    assert runner.arms == ["left", "right"]
    assert runner.answers[1][0] and runner.answers[2][0], runner.answers
    assert r["sim_time"] < 4


@needs_sim
def test_joint_controller_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="gripper tip"):
        _run(tmp_path, monkeypatch, [], "controller=joint_position")


@needs_sim
def test_program_sent_from_the_web_page(tmp_path, monkeypatch):
    from skydive_plus.ui.server import App
    monkeypatch.setattr(FakeRunner, "script", [MoveRequest(1, "", [0.5, 0.0, 0.45])])
    app = App(None, ["action_space=ros2_code", f"action_space.runner={{type: '{HERE}'}}", "model=panel",
                     "run.ui_cameras=[front]", "run.ui_fps=2", "recorder.video=false",
                     f"recorder.root={tmp_path.as_posix()}"])

    def wait(cond):
        end = time.monotonic() + 30
        while not (ok := cond()) and time.monotonic() < end:
            time.sleep(0.05)
        return ok

    try:
        assert app.ready.wait(60) and app.session, app.error
        assert app.state()["program"] is True
        app.command("start", {})
        assert app.command("panel", {"gripper": "close"})[0] == 409       # buttons are single steps
        assert app.command("panel", {"raw": "up\n```python\npass\n```"})[0] == 200
        assert wait(lambda: app.thoughts()["steps"] and app.thoughts()["steps"][0]["output"])
        (step,) = app.thoughts()["steps"]
        assert step["thought"] == "up" and step["actions"] == [{"program": "pass\n"}]
        assert "all done" in step["output"] and app.session.action_space.runner.answers[1][0]
    finally:
        app.shutdown()
