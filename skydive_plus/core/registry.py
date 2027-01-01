"""Plugin registry.

Every swappable part of the platform is a *kind* (model, arm, end_effector, ...).
Implementations register themselves under a short name; YAML config picks one with
``type: <name>``. Third-party plugins need no change here: use
``type: "my_package.my_module:MyClass"`` in config and it is imported on demand.
"""
from __future__ import annotations

import importlib
from typing import Any, Callable

KINDS = (
    "model", "arm", "end_effector", "sim", "scene", "perception", "sensor",
    "action_space", "controller", "prompt", "safety", "recorder", "finetune", "compute",
    "code_runner",
)

_REGISTRY: dict[str, dict[str, type]] = {k: {} for k in KINDS}

# Built-in implementations live in these packages; importing them fills the registry.
_BUILTIN_PACKAGES = {
    "model": "skydive_plus.models",
    "arm": "skydive_plus.arms",
    "end_effector": "skydive_plus.end_effectors",
    "sim": "skydive_plus.sim",
    "scene": "skydive_plus.scenes",
    "perception": "skydive_plus.perception",
    "sensor": "skydive_plus.sensors",
    "action_space": "skydive_plus.action_spaces",
    "controller": "skydive_plus.controllers",
    "prompt": "skydive_plus.prompts",
    "safety": "skydive_plus.safety",
    "recorder": "skydive_plus.recorders",
    "finetune": "skydive_plus.finetune",
    "compute": "skydive_plus.compute",
    "code_runner": "skydive_plus.code_runners",
}


def register(kind: str, name: str) -> Callable[[type], type]:
    if kind not in _REGISTRY:
        raise KeyError(f"unknown module kind {kind!r}; known: {KINDS}")

    def deco(cls: type) -> type:
        if name in _REGISTRY[kind] and _REGISTRY[kind][name] is not cls:
            raise KeyError(f"{kind} {name!r} registered twice")
        _REGISTRY[kind][name] = cls
        cls.registry_name = name
        return cls

    return deco


def _load_builtins(kind: str) -> None:
    importlib.import_module(_BUILTIN_PACKAGES[kind])


def resolve(kind: str, type_name: str) -> type:
    if ":" in type_name:  # external plugin "pkg.module:Class"
        mod, _, attr = type_name.partition(":")
        return getattr(importlib.import_module(mod), attr)
    _load_builtins(kind)
    try:
        return _REGISTRY[kind][type_name]
    except KeyError:
        raise KeyError(
            f"no {kind} named {type_name!r}. Available: {sorted(_REGISTRY[kind])}"
        ) from None


def build(kind: str, cfg: dict[str, Any] | None, **extra: Any) -> Any:
    """Instantiate ``cfg['type']`` of ``kind`` with the remaining keys as kwargs."""
    if cfg is None:
        raise ValueError(f"missing config for {kind}")
    cfg = dict(cfg)
    type_name = cfg.pop("type")
    cls = resolve(kind, type_name)
    return cls(**cfg, **extra)


def available(kind: str) -> list[str]:
    _load_builtins(kind)
    return sorted(_REGISTRY[kind])
