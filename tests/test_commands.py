import pytest

from skydive_plus.ui.commands import HALT, parse_command, split_reason


def moves(text):
    return [(a["move"], a["rotate"], a["gripper"]) for r in parse_command(text) for a in r["actions"]]


def test_several_moves_in_one_line():
    assert moves("x+3 y-2 ; z-5 ; close ; z+10") == [
        ([3, -2, 0], 0, "keep"), ([0, 0, -5], 0, "keep"), ([0, 0, 0], 0, "close"), ([0, 0, 10], 0, "keep")]


def test_words_and_gripper_order():
    assert moves("Forward 2 left 3cm then turn right 15, open") == [
        ([2, 3, 0], 0, "keep"), ([0, 0, 0], -15, "keep"), ([0, 0, 0], 0, "open")]
    assert [m[2] for m in moves("z-5 close z+5")] == ["keep", "close", "keep"]


def test_long_moves_are_split_and_chunked():
    replies = parse_command("z-25; x-30")
    assert [len(r["actions"]) for r in replies] == [5, 1]
    acts = [a for r in replies for a in r["actions"]]
    assert sum(a["move"][2] for a in acts) == pytest.approx(-25, abs=0.01)
    assert max(abs(v) for a in acts for v in a["move"]) <= 10


def test_stop_and_done():
    out = parse_command("z-5; stop; done")
    assert out[0]["actions"] and out[1] is HALT and out[2] == {"thought": "", "actions": [], "done": True}


@pytest.mark.parametrize("bad", ["", "  ; ", "fly", "x", "x+3 banana", "up", "z-500", "closed", "x+1.2.3"])
def test_nothing_runs_when_part_is_not_understood(bad):
    with pytest.raises(ValueError):
        parse_command(bad)


def test_reason_after_hash():
    assert split_reason("x+3 y-2 # 方块在右边, z-5") == ("x+3 y-2", "方块在右边, z-5")
    assert split_reason("# only a reason") == ("", "only a reason") and split_reason("z-5") == ("z-5", "")


def test_commands_for_two_arms():
    arms = ["left", "right"]

    def acts(text, arm=""):
        return [{k: (v["move"], v["gripper"]) for k, v in a.items() if k != "duration"}
                for r in parse_command(text, arms, arm) for a in r["actions"]]

    # no ; between them: at the same time. After a ; the last named arm goes on.
    assert acts("left: x+3 right: y-2 ; z-5") == [
        {"left": ([3, 0, 0], "keep"), "right": ([0, -2, 0], "keep")}, {"right": ([0, 0, -5], "keep")}]
    assert acts("both: close ; l: up 2") == [
        {"left": ([0, 0, 0], "close"), "right": ([0, 0, 0], "close")}, {"left": ([0, 0, 2], "keep")}]
    assert acts("r+15 left 2", "right") == [{"right": ([0, 2, 0], "keep")}]      # a turn and a direction
    # the longer move decides how many steps there are
    assert acts("left: z+20 right: z+2") == [{"left": ([0, 0, 10], "keep"), "right": ([0, 0, 1], "keep")}] * 2
    for bad in ("x+3", "middle: x+3", "left: fly"):
        with pytest.raises(ValueError):
            parse_command(bad, arms)
    with pytest.raises(ValueError, match="one arm"):
        parse_command("left: x+3")
