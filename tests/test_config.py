from pathlib import Path

import pytest
import yaml

from skydive_plus.core.config import CONFIG_DIR, load_config


def test_default_config_loads_groups():
    cfg = load_config()
    assert cfg["model"]["type"] == "scripted"
    assert cfg["arm"]["type"] == "mjcf"
    assert "defaults" not in cfg


def test_group_swap_and_dotted_override():
    cfg = load_config(overrides=["model=claude", "model.effort=high", "run.mode=realtime"])
    assert cfg["model"]["type"] == "anthropic"
    assert cfg["model"]["effort"] == "high"
    assert cfg["run"]["mode"] == "realtime"


def test_values_are_parsed_as_yaml():
    cfg = load_config(overrides=["run.max_time=12.5", "safety.low=[0, 0, 0]"])
    assert cfg["run"]["max_time"] == 12.5
    assert cfg["safety"]["low"] == [0, 0, 0]


def test_unknown_group_name_lists_options():
    with pytest.raises(FileNotFoundError, match="Options"):
        load_config(overrides=["model=nope"])


def test_bad_override_rejected():
    with pytest.raises(ValueError):
        load_config(overrides=["model"])


def test_file_section_merges_over_group(tmp_path: Path):
    p = tmp_path / "exp.yaml"
    p.write_text(yaml.safe_dump({"defaults": {"safety": "workspace"}, "safety": {"max_step": 0.03}}))
    cfg = load_config(p, config_dir=CONFIG_DIR)
    assert cfg["safety"]["type"] == "workspace"
    assert cfg["safety"]["max_step"] == 0.03


def test_every_shipped_config_builds_or_is_data():
    """Each YAML must name a registered type (catches typos in configs)."""
    from skydive_plus.core.registry import resolve
    kinds = {"model": "model", "arm": "arm", "end_effector": "end_effector",
             "action_space": "action_space", "safety": "safety", "compute": "compute"}
    for group, kind in kinds.items():
        for f in (CONFIG_DIR / group).glob("*.yaml"):
            resolve(kind, yaml.safe_load(f.read_text(encoding="utf-8"))["type"])
