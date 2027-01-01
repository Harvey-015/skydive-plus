from __future__ import annotations

from pathlib import Path

from ..core.registry import register
from .base import Model


@register("model", "program_file")
class ProgramFile(Model):
    """Answers with programs from files, one per turn, then says it is done. For programs written
    by hand or by an assistant outside the platform (action_space=ros2_code)."""

    def __init__(self, files: list[str]):
        self.files = [files] if isinstance(files, str) else list(files)
        self.reset()

    def reset(self):
        self._left = list(self.files)

    def act(self, prompt, obs):
        if not self._left:
            return "DONE", {}
        path = Path(self._left.pop(0))
        return f"{path.name}\n```python\n{path.read_text(encoding='utf-8')}\n```", {}
