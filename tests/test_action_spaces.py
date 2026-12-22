import math

import numpy as np
import pytest

from skydive_plus.action_spaces import ParseError, extract_json
from skydive_plus.core.registry import build
from skydive_plus.core.types import EEGoal, JointGoal

REF = {"pos": [0.5, 0.0, 0.2], "yaw": 0.0, "q": [0.0] * 6}


def test_extract_json_handles_fences_and_prose():
    assert extract_json('ok ```json\n{"a": 1}\n``` done') == {"a": 1}
    assert extract_json('I will move. {"a": {"b": 2}} thanks') == {"a": {"b": 2}}
    with pytest.raises(ParseError):
        extract_json("no json here")


def test_ee_delta_accumulates_chunk_in_cm():
    space = build("action_space", {"type": "ee_delta", "unit": "cm"})
    text = ('{"thought": "t", "done": false, "actions": ['
            '{"move": [2, 0, -1], "rotate": 90, "gripper": "open", "duration": 0.4},'
            '{"move": [0, 3, 0], "gripper": "close"}]}')
    goals, done, thought = space.parse(text, REF)
    assert [type(g) for g in goals] == [EEGoal, EEGoal]
    np.testing.assert_allclose(goals[0].pos, [0.52, 0.0, 0.19])
    np.testing.assert_allclose(goals[1].pos, [0.52, 0.03, 0.19])
    assert math.isclose(goals[0].yaw, math.pi / 2)
    assert goals[0].gripper == 0.0 and goals[1].gripper == 1.0
    assert goals[0].duration == 0.4 and goals[1].duration == space.default_duration
    assert not done and thought == "t"


def test_ee_delta_limits_chunk_length():
    space = build("action_space", {"type": "ee_delta", "max_actions": 2})
    goals, _, _ = space.parse('{"actions": [{"move": [1,0,0]}, {"move": [1,0,0]}, {"move": [1,0,0]}]}', REF)
    assert len(goals) == 2


@pytest.mark.parametrize("bad", ['{"actions": [{"move": [1, 2]}]}',
                                 '{"actions": [{"gripper": "sideways"}]}',
                                 '{"actions": 5}'])
def test_ee_delta_rejects_bad_actions(bad):
    space = build("action_space", {"type": "ee_delta"})
    with pytest.raises(ParseError):
        space.parse(bad, REF)


def test_joint_delta_in_degrees():
    space = build("action_space", {"type": "joint_delta"})
    goals, done, _ = space.parse('{"actions": [{"joints": [90, 0, 0, 0, 0, 0]}], "done": true}', REF)
    assert isinstance(goals[0], JointGoal)
    assert math.isclose(goals[0].q[0], math.pi / 2)
    assert done
    with pytest.raises(ParseError):
        space.parse('{"actions": [{"joints": [1, 2]}]}', REF)


def test_schema_and_instructions_exist():
    space = build("action_space", {"type": "ee_delta"})
    assert "move" in space.instructions()
    assert space.json_schema()["required"] == ["thought", "actions", "done"]
