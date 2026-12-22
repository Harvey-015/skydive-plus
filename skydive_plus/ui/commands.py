"""Short text commands for the arm, e.g. ``x+3 y-2; z-5; close``.

The /skydive page sends these for its buttons, keys and command box, so that an operator
who works through the screen has one small language, and several moves fit in one entry.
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
    (?P<axis>[xyzr]) \s* (?P<val>[+-]?\s*\d+(?:\.\d+)?)
  | (?:turn|rotate) \s+ (?P<turn>left|right) \s+ (?P<deg>\d+(?:\.\d+)?)
  | (?P<word>forward|backward|back|left|right|up|down) \s* (?P<dist>\d+(?:\.\d+)?)
  | (?P<act>open|close|stop|halt|done) \b
  | (?P<sep>[;,\n]|then\b)
)(?:\s*(?:cm|deg|°))?""", re.X)


def split_reason(text: str) -> tuple[str, str]:
    """-> (commands, reason)"""
    commands, _, reason = text.partition("#")
    return commands.strip(), reason.strip()


def _move(d: dict[str, float]) -> list[dict]:
    dist = math.sqrt(sum(d[a] ** 2 for a in "xyz"))
    if dist > 60 or abs(d["r"]) > 180:
        raise ValueError("too far: at most 60 cm and 180 degrees per move")
    n = max(1, math.ceil(dist / MAX_STEP - 1e-9), math.ceil(abs(d["r"]) / 45 - 1e-9))
    seconds = max(dist / SPEED, abs(d["r"]) / TURN_SPEED) / n
    one = {"move": [round(d[a] / n, 4) for a in "xyz"], "rotate": round(d["r"] / n, 3),
           "gripper": "keep", "duration": round(max(0.15, seconds), 3)}
    return [one] * n


def parse_command(text: str) -> list:
    """-> replies in the ee_delta format, or HALT, in order. ValueError if anything in the
    text is not understood: then nothing at all is carried out."""
    actions: list = []
    move = dict.fromkeys("xyzr", 0.0)

    def flush():
        nonlocal move
        if any(move.values()):
            actions.extend(_move(move))
        move = dict.fromkeys("xyzr", 0.0)

    text = text.strip().lower().replace("−", "-")
    pos = 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f"not understood: {text[pos:pos + 20].strip()!r}; {HELP}")
        pos = m.end()
        if m["axis"]:
            move[m["axis"]] += float(m["val"].replace(" ", ""))
        elif m["turn"]:
            move["r"] += float(m["deg"]) * (1 if m["turn"] == "left" else -1)
        elif m["word"]:
            axis, sign = WORDS[m["word"]]
            move[axis] += sign * float(m["dist"])
        else:
            flush()
            if m["act"] in ("open", "close"):
                actions.append({"move": [0, 0, 0], "rotate": 0, "gripper": m["act"], "duration": 0.6})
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
