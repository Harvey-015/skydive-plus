import json

import numpy as np

from skydive_plus.core.registry import build
from skydive_plus.core.types import Observation


def _obs(t=0.0):
    return Observation(t=t, images={"front": np.zeros((4, 4, 3), np.uint8)},
                       state={"tcp_pos_m": [0.5, 0.0, 0.2], "tcp_yaw_deg": 0.0, "gripper": "open"},
                       task="pick the red cube")


def test_prompt_keeps_images_only_on_newest_turn():
    p = build("prompt", {"type": "default", "history": 2})
    p.reset(task="pick", scene="table", robot="arm", action_format="JSON")
    assert "pick" in p.system and "JSON" in p.system
    for i in range(4):
        prompt = p.build(_obs(i), feedback=["note"] if i == 3 else [])
        p.record("{}")
    assert prompt.turns[0].role == "user"
    assert [bool(t.images) for t in prompt.turns] == [False] * (len(prompt.turns) - 1) + [True]
    assert len(prompt.turns) <= 2 * 2 + 1
    assert "notes: note" in prompt.turns[-1].text


def test_human_model_returns_queued_text():
    m = build("model", {"type": "human", "timeout": 1})
    m.inbox.put('{"actions": []}')
    text, _ = m.act(None, _obs())
    assert json.loads(text) == {"actions": []}


def test_scripted_output_parses_with_ee_delta():
    m = build("model", {"type": "scripted"})
    obs = _obs()
    obs.privileged = {"target": "red_cube", "red_cube_pos": [0.55, 0.05, 0.02],
                      "target_quat": [1, 0, 0, 0]}
    text, _ = m.act(None, obs)
    goals, done, _ = build("action_space", {"type": "ee_delta"}).parse(
        text, {"pos": obs.state["tcp_pos_m"], "yaw": 0.0})
    assert len(goals) == 1 and not done
