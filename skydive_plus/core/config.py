"""Tiny config system: one YAML per run, with group swaps and dotted overrides.

    skydive-run                               # configs/default.yaml
    skydive-run model=claude arm=ur5e         # swap groups -> configs/<group>/<name>.yaml
    skydive-run model.effort=high run.mode=realtime
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and "type" not in v:
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def read_file(path: str | Path) -> dict[str, Any]:
    """A run config as written; with ``base: other.yaml`` it only holds what differs from
    that file (looked up next to it)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("base", None)
    return _merge(read_file(path.parent / base), cfg) if base else cfg


def load_group(group: str, name: str, config_dir: Path = CONFIG_DIR) -> dict:
    path = config_dir / group / f"{name}.yaml"
    if not path.exists():
        options = sorted(p.stem for p in (config_dir / group).glob("*.yaml"))
        raise FileNotFoundError(f"{path} not found. Options for {group}: {options}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_config(path: str | Path | None = None, overrides: list[str] | None = None,
                config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    path = Path(path) if path else config_dir / "default.yaml"
    cfg = read_file(path)
    # `defaults: {model: scripted, arm: franka}` -> load each group file
    for group, name in (cfg.pop("defaults", None) or {}).items():
        cfg[group] = _merge(load_group(group, name, config_dir), cfg.get(group) or {})
    for ov in overrides or []:
        key, sep, raw = ov.partition("=")
        if not sep:
            raise ValueError(f"override must be key=value, got {ov!r}")
        val = yaml.safe_load(raw)
        if "." not in key and isinstance(val, str) and (config_dir / key).is_dir():
            cfg[key] = load_group(key, val, config_dir)       # group swap
            continue
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = val
    return cfg
