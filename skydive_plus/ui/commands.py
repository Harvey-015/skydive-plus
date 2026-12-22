"""Short text commands for the arm, e.g. ``x+3 y-2; z-5; close``.

The /skydive page sends these for its buttons, keys and command box, so that an operator
who works through the screen has one small language, and several moves fit in one entry.
With several arms, ``left:`` / ``right:`` / ``both:`` choose who moves until the next such
word; moves without a ``;`` between them run at the same time: ``left: x+3 right: y-2``.
Text after ``#`` is the operator's reason: ``x+3 y-2  # the cube is right of the cross``.
"""
from __future__ import annotations

import math
import re

HALT = object()
HELP = "use e.g. x+3 y-2 ; z-5 ; r+15 ; open ; close ; stop ; done  (cm, degrees)"

SPEED = 15.0            # cm/s
TURN_SPEED = 60.0       # deg/s
MAX_STEP = 10.0         # cm; the safety layer cuts longer single steps
MAX_CHUNK = 5           # actions per reply (ee_delta's default limit)
WORDS = {"forward": ("x", 1), "back": ("x", -1), "backward": ("x", -1), "left": ("y", 1),
         "right": ("y", -1), "up": ("z", 1), "down": ("z", -1)}
TOKEN = re.compile(r"""\s*(?:
    (?P<arm>[a-z_]\w*) \s* :
  | (?P<axis>[xyzr]) \s* (?P<val>[+-]?\s*\d+(?:\.\d+)?)
  | (?:turn|rotate) \s+ (?P<turn>left|right) \s+ (?P<deg>\d+(?:\.\d+)?)
  | (?P<word>forward|backward|back|left|right|up|down) \s* (?P<dist>\d+(?:\.\d+)?)
  | (?P<act>open|close|stop|halt|done) \b
  | (?P<sep>[;,\n]|then\b)
)(?:\s*(?:cm|deg|°))?""", re.X)


def split_reason(text: str) -> tuple[str, str]:
    """-> (commands, reason)"""
    commands, _, reason = text.partition("#")
    return commands.strip(), reason.strip()


def pick_arms(word: str, arms) -> list[str]:
    """``left``, ``l``, or ``both`` / ``all`` -> arm names"""
    if word in ("both", "all", "b"):
        return list(arms)
    found = [a for a in arms if a == word] or [a for a in arms if word and a.startswith(word)]
    if len(found) != 1:
        raise ValueError(f"say which arm: {', '.join(arms)} or both")
    return found


def _move(moves: dict[str, dict[str, float]]) -> list[dict]:
    """One move per arm, all at the same time, cut into steps the safety layer accepts."""
    n, seconds = 1, 0.0
    for d in moves.values():
        dist = math.sqrt(sum(d[a] ** 2 for a in "xyz"))
        if dist > 60 or abs(d["r"]) > 180:
            raise ValueError("too far: at most 60 cm and 180 degrees per move")
        n = max(n, math.ceil(dist / MAX_STEP - 1e-9), math.ceil(abs(d["r"]) / 45 - 1e-9))
        seconds = max(seconds, dist / SPEED, abs(d["r"]) / TURN_SPEED)
    one = {arm: {"move": [round(d[a] / n, 4) for a in "xyz"], "rotate": round(d["r"] / n, 3), "gripper": "keep"}
           for arm, d in moves.items()}
    return [_action(one, round(max(0.15, seconds / n), 3))] * n


def _action(steps: dict[str, dict], duration: float) -> dict:
    """In the action format: a single arm (named "") has its fields directly in the action."""
    return {**(steps[""] if "" in steps else steps), "duration": duration}


def parse_command(text: str, arms=(), arm: str = "") -> list:
    """-> replies in the ee_delta format, or HALT, in order. ValueError if anything in the
    text is not understood: then nothing at all is carried out. For a robot with several
    ``arms``, ``arm`` is the one meant until the text names another."""
    actions: list = []
    moves: dict[str, dict[str, float]] = {}
    who = [""] if not arms else pick_arms(arm, arms) if arm else []

    def add(axis: str, value: float):
        for a in chosen():
            moves.setdefault(a, dict.fromkeys("xyzr", 0.0))[axis] += value

    def chosen():
        return who or pick_arms("", arms)          # nobody named yet: raises

    def flush():
        todo = {a: d for a, d in moves.items() if any(d.values())}
        if todo:
            actions.extend(_move(todo))
        moves.clear()

    text = text.strip().lower().replace("−", "-")
    pos = 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f"not understood: {text[pos:pos + 20].strip()!r}; {HELP}")
        pos = m.end()
        if m["arm"]:
            if not arms:
                raise ValueError(f"this robot has one arm, leave out {m['arm']!r}")
            who = pick_arms(m["arm"], arms)
        elif m["axis"]:
            add(m["axis"], float(m["val"].replace(" ", "")))
        elif m["turn"]:
            add("r", float(m["deg"]) * (1 if m["turn"] == "left" else -1))
        elif m["word"]:
            axis, sign = WORDS[m["word"]]
            add(axis, sign * float(m["dist"]))
        else:
            flush()
            if m["act"] in ("open", "close"):
                grip = {"move": [0, 0, 0], "rotate": 0, "gripper": m["act"]}
                actions.append(_action({a: grip for a in chosen()}, 0.6))
            elif m["act"] in ("stop", "halt"):
                actions.append(HALT)
            elif m["act"] == "done":
                actions.append("done")
    flush()
    if not actions:
        raise ValueError(f"empty command; {HELP}")

    out: list = []
    chunk: list[dict] = []

    def send(done=False):
        nonlocal chunk
        if chunk or done:
            out.append({"thought": "", "actions": chunk, "done": done})
        chunk = []

    for a in actions:
        if a is HALT:
            send()
            out.append(HALT)
        elif a == "done":
            send(done=True)
        else:
            chunk.append(a)
            if len(chunk) == MAX_CHUNK:
                send()
    send()
    return out
