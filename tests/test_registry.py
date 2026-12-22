import pytest

from skydive_plus.core.registry import KINDS, available, build, register, resolve


def test_every_kind_loads():
    for kind in KINDS:
        assert isinstance(available(kind), list)


def test_builtin_names():
    assert {"scripted", "human", "openai", "openai_compatible", "anthropic"} <= set(available("model"))
    assert {"ee_delta", "joint_delta"} <= set(available("action_space"))
    assert {"none", "workspace"} <= set(available("safety"))


def test_unknown_type_lists_options():
    with pytest.raises(KeyError, match="Available"):
        resolve("model", "does_not_exist")


def test_external_plugin_by_path():
    cls = resolve("safety", "skydive_plus.safety.builtin:NoSafety")
    assert cls.__name__ == "NoSafety"


def test_build_passes_params():
    ws = build("safety", {"type": "workspace", "max_step": 0.02})
    assert ws.max_step == 0.02


def test_register_rejects_unknown_kind():
    with pytest.raises(KeyError):
        register("not_a_kind", "x")


def test_register_rejects_duplicate_name():
    @register("safety", "_dup_test")
    class A:
        pass

    with pytest.raises(KeyError):
        @register("safety", "_dup_test")
        class B:
            pass
