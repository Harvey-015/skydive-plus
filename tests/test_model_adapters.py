"""Model adapters against a local stand-in server: the real SDKs, real HTTP, no paid calls.

The stub answers like the OpenAI Responses API, OpenAI Chat Completions (Ollama, vLLM,
Qwen DashScope) and the Anthropic Messages API, and records what it was sent.
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from skydive_plus.core.registry import build
from skydive_plus.core.types import Observation
from skydive_plus.prompts.base import Prompt, Turn

pytest.importorskip("openai")
pytest.importorskip("anthropic")

REPLY = json.dumps({"thought": "down a bit",
                    "actions": [{"move": [0, 0, -2], "rotate": 0, "gripper": "keep", "duration": 0.5}],
                    "done": True})


class Stub:
    def __init__(self):
        self.requests: list[tuple[str, dict]] = []
        self.reply = REPLY
        self.stop_reason = "end_turn"
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                path = self.path.split("?")[0]
                stub.requests.append((path, body))
                if path.endswith("/chat/completions"):
                    out = {"id": "c1", "object": "chat.completion", "created": 0, "model": body["model"],
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": stub.reply}}],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
                elif path.endswith("/responses"):
                    out = {"id": "r1", "object": "response", "created_at": 0, "model": body["model"],
                           "status": "completed", "parallel_tool_calls": False, "tool_choice": "auto",
                           "tools": [], "output": [{"type": "message", "id": "m1", "role": "assistant",
                                                    "status": "completed",
                                                    "content": [{"type": "output_text", "text": stub.reply,
                                                                 "annotations": []}]}],
                           "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                                     "input_tokens_details": {"cached_tokens": 0},
                                     "output_tokens_details": {"reasoning_tokens": 0}}}
                elif path.endswith("/messages"):
                    out = {"id": "msg1", "type": "message", "role": "assistant", "model": body["model"],
                           "content": [{"type": "text", "text": stub.reply}] if stub.stop_reason != "refusal" else [],
                           "stop_reason": stub.stop_reason, "stop_sequence": None,
                           "usage": {"input_tokens": 10, "output_tokens": 5}}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"


@pytest.fixture
def stub(monkeypatch):
    s = Stub()
    monkeypatch.setenv("STUB_KEY", "test-key-not-real")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    yield s
    s.httpd.shutdown()


def _prompt():
    img = np.zeros((24, 32, 3), np.uint8)
    img[..., 0] = 255
    return Prompt("SYSTEM: control the arm", [
        Turn("user", "t = 0 s", {}), Turn("assistant", '{"actions": []}'),
        Turn("user", "t = 1 s. Task: pick the red cube", {"front": img})])


def _obs():
    return Observation(t=1.0, images={}, state={}, task="pick the red cube")


def test_openai_compatible_sends_images_and_returns_text(stub):
    m = build("model", {"type": "openai_compatible", "model": "qwen2.5vl:7b",
                        "base_url": stub.url + "/v1", "api_key_env": "STUB_KEY"})
    text, usage = m.act(_prompt(), _obs())
    assert text == REPLY and usage["total_tokens"] == 15
    path, body = stub.requests[-1]
    assert path == "/v1/chat/completions" and body["model"] == "qwen2.5vl:7b"
    assert body["messages"][0] == {"role": "system", "content": "SYSTEM: control the arm"}
    last = body["messages"][-1]["content"]
    assert any(c.get("type") == "image_url" and c["image_url"]["url"].startswith("data:image/jpeg;base64,")
               for c in last)
    assert body["messages"][2] == {"role": "assistant", "content": '{"actions": []}'}


def test_openai_responses_sends_images_and_returns_text(stub):
    m = build("model", {"type": "openai", "model": "gpt-5", "base_url": stub.url + "/v1",
                        "api_key_env": "STUB_KEY"})
    text, _ = m.act(_prompt(), _obs())
    assert text == REPLY
    path, body = stub.requests[-1]
    assert path == "/v1/responses" and body["instructions"] == "SYSTEM: control the arm"
    assert body["reasoning"] == {"effort": "low"}
    assert any(c.get("type") == "input_image" for c in body["input"][-1]["content"])


def test_anthropic_sends_images_effort_and_fallbacks(stub):
    m = build("model", {"type": "anthropic", "base_url": stub.url})
    text, usage = m.act(_prompt(), _obs())
    assert text == REPLY and usage == {"input_tokens": 10, "output_tokens": 5}
    path, body = stub.requests[-1]
    assert path == "/v1/messages" and body["model"] == "claude-opus-5-5"
    assert body["system"] == "SYSTEM: control the arm"
    assert body["output_config"] == {"effort": "low"} and body["fallbacks"] == "default"
    assert any(c["type"] == "image" for c in body["messages"][-1]["content"])


def test_anthropic_refusal_raises(stub):
    stub.stop_reason = "refusal"
    m = build("model", {"type": "anthropic", "base_url": stub.url, "fallbacks": False})
    with pytest.raises(RuntimeError, match="refused"):
        m.act(_prompt(), _obs())


def _assets_ok():
    from skydive_plus.assets import ASSET_DIR
    return (ASSET_DIR / "menagerie" / "franka_emika_panda" / "panda_nohand.xml").exists()


@pytest.mark.skipif(not (_assets_ok() or os.environ.get("SKYDIVE_REQUIRE_ASSETS")),
                    reason="robot models not downloaded")
def test_closed_loop_through_http_model(stub, tmp_path):
    """Session -> prompt with camera frame -> HTTP model -> parse -> safety -> arm moves."""
    pytest.importorskip("mujoco")
    from skydive_plus.core.config import load_config
    from skydive_plus.core.session import Session
    cfg = load_config(overrides=["model=local_ollama", f"model.base_url={stub.url}/v1",
                                 f"recorder.root={tmp_path}", "recorder.video=false",
                                 "run.ui_cameras=[]", "run.realtime_factor=0", "run.max_time=10"])
    s = Session(cfg)
    try:
        s.reset(0)
        z0 = s.sim.tcp_pose()[0][2]
        r = s.run(seed=0)
        z1 = s.sim.tcp_pose()[0][2]
    finally:
        s.close()
    assert r["reason"] == "model_done" and r["decisions"] == 1 and r["parse_errors"] == 0, r
    assert abs((z0 - z1) - 0.02) < 0.005
    body = stub.requests[-1][1]
    assert "Task: Pick up the red cube" in json.dumps(body)
    assert sum(c.get("type") == "image_url" for c in body["messages"][-1]["content"]) >= 1
