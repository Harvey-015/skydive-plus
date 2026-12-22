from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Compute(ABC):
    """Where the model runs, and how this program reaches it.

    The control loop calls ``start()`` before building the model, passes the model
    config through ``configure_model()``, and calls ``stop()`` at the end. Running the
    whole program on a server (and opening its Web UI from your PC) is a deployment
    choice, not a module: start `skydive` there and forward the UI port.
    """

    def start(self) -> None:
        pass

    @abstractmethod
    def configure_model(self, model_cfg: dict[str, Any]) -> dict[str, Any]:
        """-> the model config to build, e.g. with ``base_url`` pointing at the server."""

    def stop(self) -> None:
        pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
