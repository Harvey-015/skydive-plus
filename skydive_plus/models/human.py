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

    def clear(self) -> None:
        """Drop presses (and stop markers) left over from the last run."""
        while not self.inbox.empty():
            self.inbox.get_nowait()

    def submit(self, reply: str) -> None:
        self.inbox.put(reply)

    def interrupt(self) -> None:
        self.inbox.put(None)

    def act(self, prompt, obs):
        reply = self.inbox.get(timeout=self.timeout)
        if reply is None:
            raise InterruptedError("stopped while waiting for input")
        return reply, {}
