from __future__ import annotations

import shutil
import socket
import subprocess
import time
from typing import Any

from ..core.registry import register
from .base import Compute

# Model types that talk to an OpenAI-style HTTP server and therefore accept base_url.
_URL_MODELS = {"openai", "openai_compatible"}


def _with_base_url(model_cfg: dict[str, Any], url: str) -> dict[str, Any]:
    if model_cfg.get("type") not in _URL_MODELS:
        raise ValueError(
            f"compute can only redirect models of type {sorted(_URL_MODELS)}, "
            f"not {model_cfg.get('type')!r}; use compute=local for it")
    return {**model_cfg, "base_url": url}


@register("compute", "local")
class Local(Compute):
    """The model config is used as written: a cloud API, or a server on this PC (Ollama)."""

    def configure_model(self, model_cfg):
        return dict(model_cfg)


@register("compute", "remote_url")
class RemoteURL(Compute):
    """A model server reachable directly, e.g. a cloud GPU with an open port or a VPN."""

    def __init__(self, url: str):
        self.url = url

    def configure_model(self, model_cfg):
        return _with_base_url(model_cfg, self.url)


@register("compute", "ssh_tunnel")
class SSHTunnel(Compute):
    """Reach a model server on an SSH machine (e.g. a school GPU server) through
    ``ssh -N -L local_port:remote_host:remote_port user@host``.

    The model server itself (e.g. ``vllm serve ...``) must already be running there.
    Uses the system ``ssh`` with your own keys / config; no password is handled here.
    """

    def __init__(self, host: str, user: str | None = None, port: int = 22,
                 remote_port: int = 8000, remote_host: str = "localhost",
                 local_port: int = 8000, path: str = "/v1", identity_file: str | None = None,
                 connect_timeout: float = 15.0):
        self.host, self.user, self.port = host, user, port
        self.remote_port, self.remote_host, self.local_port = remote_port, remote_host, local_port
        self.path, self.identity_file, self.timeout = path, identity_file, connect_timeout
        self._proc: subprocess.Popen | None = None

    def command(self) -> list[str]:
        cmd = ["ssh", "-N", "-o", "ExitOnForwardFailure=yes",
               "-L", f"{self.local_port}:{self.remote_host}:{self.remote_port}", "-p", str(self.port)]
        if self.identity_file:
            cmd += ["-i", self.identity_file]
        cmd.append(f"{self.user}@{self.host}" if self.user else self.host)
        return cmd

    @property
    def url(self) -> str:
        return f"http://localhost:{self.local_port}{self.path}"

    def configure_model(self, model_cfg):
        return _with_base_url(model_cfg, self.url)

    def start(self):
        if shutil.which("ssh") is None:
            raise RuntimeError("`ssh` not found; install OpenSSH (built into Windows 10+)")
        self._proc = subprocess.Popen(self.command())
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"ssh tunnel exited with code {self._proc.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", self.local_port), timeout=0.5):
                    return
            except OSError:
                time.sleep(0.2)
        self.stop()
        raise TimeoutError(f"ssh tunnel to {self.host} did not open within {self.timeout}s")

    def stop(self):
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
