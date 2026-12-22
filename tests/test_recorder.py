import re

import pytest

from skydive_plus.core.registry import build


@pytest.mark.parametrize("model", ["qwen2.5vl:7b", "org/model", 'a<b>c"d|e?f*g\\h', "ends with dot."])
def test_folder_name_is_legal_on_windows(tmp_path, model):
    r = build("recorder", {"type": "episode_dir", "root": str(tmp_path), "video": False})
    r.start({}, {"model": model})
    run_dir = r.finish({})
    (made,) = tmp_path.iterdir()
    assert str(made) == run_dir and (made / "summary.json").exists()
    assert not re.search(r'[<>:"/\\|?*]', made.name) and made.name[-1] not in ". "


def test_runs_in_the_same_second_get_their_own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr("time.strftime", lambda fmt: "20261222_120000")
    dirs = []
    for i in range(3):
        r = build("recorder", {"type": "episode_dir", "root": str(tmp_path / "runs"), "video": False})
        r.start({"run": i}, {"model": "m"})
        dirs.append(r.finish({"n": i}))
    assert len(set(dirs)) == 3 == len(list((tmp_path / "runs").iterdir()))
