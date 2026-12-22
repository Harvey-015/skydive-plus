from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class Exporter(ABC):
    """Turns recorded episodes into a training set (SFT chat data, LeRobot, RLDS...)."""

    @abstractmethod
    def export(self, run_dirs: list[Path], out: Path) -> int:
        """-> number of samples written"""
