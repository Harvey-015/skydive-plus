from __future__ import annotations

import queue

from ..core.registry import register
from .base import Model


@register("model", "human")
class Human(Model):
    """The brain is whoever operates the Web UI: a person, ChatGPT Skydive or Claude
    computer use pressing the panel buttons (or typing action JSON). Each press is one
    reply in the action-space format. Also useful for recording demonstrations."""

    def __init__(self, timeout: float = 600.0):
        self.inbox: "queue.Queue[str | None]" = queue.Queue()
        self.timeout = timeout
        self._taken = False      # a press was taken and the model was its result not observed yet

    def reset(self) -> None:
        self.observed()

    def observed(self) -> None:
        """The current press has been carried out and the published state shows its result."""
        if self._taken:
            self._taken = False
            self.inbox.task_done()

    def open_presses(self) -> int:
        """Presses whose result has not been observed yet: waiting ones and the current one."""
        return self.inbox.unfinished_tasks

    def clear(self) -> None:
        """Drop presses (and stop markers) left over from the last run."""
        while not self.inbox.empty():
            self.inbox.get_nowait()
            self.inbox.task_done()

    def submit(self, reply: str) -> None:
        self.inbox.put(reply)

    def interrupt(self) -> None:
        self.inbox.put(None)

    def act(self, prompt, obs):
        reply = self.inbox.get(timeout=self.timeout)
        self._taken = True
        if reply is None:
            raise InterruptedError("stopped while waiting for input")
        return reply, {}
