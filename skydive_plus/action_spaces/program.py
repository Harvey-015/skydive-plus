from __future__ import annotations

import re

from ..core.registry import build, register
from ..core.types import Program
from .base import ActionSpace, ParseError

FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)```", re.S)


@register("action_space", "program")
class ProgramActions(ActionSpace):
    """The model writes a whole program instead of the next few small motions. ``runner`` is the
    code_runner module that executes it; the program's output goes back to the model."""

    whole_robot = True                # one program moves all arms
    template = "program.md"           # the prompt that fits, unless the config names another

    def __init__(self, runner: dict):
        self.runner = build("code_runner", runner)

    def instructions(self):
        return f"""Reply with one or two sentences on what you see and what the program will do, then ONE complete
Python program in a ```python block. Print what you need to know: the output and any error come back to you.
When the pictures show that the task is finished, reply with the single word DONE and no program.

{self.runner.instructions()}"""

    def parse(self, text, ref):
        blocks = FENCE.findall(text)
        if len(blocks) > 1:
            raise ParseError("give exactly one ```python block")
        if blocks:
            return [Program(code=blocks[0])], False, text[:text.index("```")].strip()
        if re.search(r"^\W*DONE\W*$", text, re.M):
            return [], True, re.sub(r"^\W*DONE\W*$", "", text, flags=re.M).strip()
        if re.search(r"^(import|from) rclpy\b", text, re.M):      # pasted without a fence
            return [Program(code=text)], False, ""
        raise ParseError("no ```python block and no DONE in the reply")
