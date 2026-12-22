from __future__ import annotations

from abc import ABC, abstractmethod


class Scene(ABC):
    """World + task: what objects exist, how they are randomized, what counts as success."""

    task: str = ""

    @abstractmethod
    def mjcf(self) -> str:
        """World MJCF (floor/table, objects, lights, cameras). The arm is attached by the sim."""

    @abstractmethod
    def reset(self, sim, rng) -> None: ...

    @abstractmethod
    def success(self, sim) -> bool: ...

    def privileged(self, sim) -> dict:
        """Ground-truth state for scripted policies / metrics. Never shown to LLMs."""
        return {}

    def describe(self) -> str:
        return ""
