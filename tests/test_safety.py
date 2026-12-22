import numpy as np

from skydive_plus.core.registry import build
from skydive_plus.core.types import EEGoal

REF = {"pos": [0.5, 0.0, 0.2], "yaw": 0.0}


def test_step_is_limited():
    ws = build("safety", {"type": "workspace", "max_step": 0.05})
    g, notes = ws.filter(EEGoal(pos=np.array([0.7, 0.0, 0.2]), duration=1.0), REF, sim=None)
    np.testing.assert_allclose(g.pos, [0.55, 0.0, 0.2])
    assert any("step" in n for n in notes)


def test_target_clipped_to_box():
    ws = build("safety", {"type": "workspace", "low": [0.15, -0.45, 0.01], "max_step": 1.0})
    g, notes = ws.filter(EEGoal(pos=np.array([0.5, 0.0, -0.1]), duration=1.0), REF, sim=None)
    assert g.pos[2] == 0.01
    assert "target clipped to workspace" in notes


def test_speed_limit_stretches_duration():
    ws = build("safety", {"type": "workspace", "max_speed": 0.1, "max_step": 1.0})
    g, _ = ws.filter(EEGoal(pos=np.array([0.6, 0.0, 0.2]), duration=0.1), REF, sim=None)
    assert np.isclose(g.duration, 1.0)


def test_none_passes_through():
    goal = EEGoal(pos=np.array([9.0, 9.0, 9.0]))
    g, notes = build("safety", {"type": "none"}).filter(goal, REF, sim=None)
    assert g is goal and notes == []
