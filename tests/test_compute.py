import socket
import sys

import pytest

from skydive_plus.core.registry import build

QWEN = {"type": "openai_compatible", "model": "qwen", "base_url": "http://old/v1"}


def test_local_keeps_model_config():
    assert build("compute", {"type": "local"}).configure_model(QWEN) == QWEN


def test_remote_url_rewrites_base_url():
    cfg = build("compute", {"type": "remote_url", "url": "http://gpu:9000/v1"}).configure_model(QWEN)
    assert cfg["base_url"] == "http://gpu:9000/v1" and cfg["model"] == "qwen"
    assert QWEN["base_url"] == "http://old/v1"          # input not mutated


def test_redirect_rejects_models_without_base_url():
    with pytest.raises(ValueError, match="compute=local"):
        build("compute", {"type": "remote_url", "url": "x"}).configure_model({"type": "anthropic"})


def test_ssh_command_and_url():
    t = build("compute", {"type": "ssh_tunnel", "host": "gpu.example.edu", "user": "alice",
                          "remote_port": 8000, "local_port": 18000, "identity_file": "k"})
    assert t.command() == ["ssh", "-N", "-o", "ExitOnForwardFailure=yes",
                           "-L", "18000:localhost:8000", "-p", "22", "-i", "k",
                           "alice@gpu.example.edu"]
    assert t.configure_model(QWEN)["base_url"] == "http://localhost:18000/v1"
    assert build("compute", {"type": "ssh_tunnel", "host": "alias"}).command()[-1] == "alias"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_tunnel_start_waits_for_port_then_stops(monkeypatch):
    """Stand-in for ssh: a process that listens on the local port, like a real tunnel."""
    port = _free_port()
    t = build("compute", {"type": "ssh_tunnel", "host": "h", "local_port": port, "connect_timeout": 10})
    listener = ("import socket,time;s=socket.socket();"
                f"s.bind(('127.0.0.1',{port}));s.listen();time.sleep(30)")
    monkeypatch.setattr(t, "command", lambda: [sys.executable, "-c", listener])
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ssh")
    with t:
        assert t._proc.poll() is None
    assert t._proc is None


def test_tunnel_reports_ssh_failure(monkeypatch):
    t = build("compute", {"type": "ssh_tunnel", "host": "h", "local_port": _free_port()})
    monkeypatch.setattr(t, "command", lambda: [sys.executable, "-c", "raise SystemExit(255)"])
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ssh")
    with pytest.raises(RuntimeError, match="255"):
        t.start()
