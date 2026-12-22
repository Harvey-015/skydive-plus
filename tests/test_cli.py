from skydive_plus.cli import main


def test_list_prints_every_kind(capsys):
    from skydive_plus.core.registry import KINDS
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for kind in KINDS:
        assert kind in out


def test_show_applies_overrides(capsys):
    assert main(["show", "model=qwen"]) == 0
    assert "openai_compatible" in capsys.readouterr().out
