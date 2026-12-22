from __future__ import annotations

import os

from ..core.registry import register
from .base import Model, jpeg_b64


def _client(base_url, api_key_env):
    from openai import OpenAI
    key = os.environ.get(api_key_env) if api_key_env else None
    return OpenAI(base_url=base_url, api_key=key or "not-needed")


@register("model", "openai")
class OpenAIResponses(Model):
    """OpenAI Responses API with image input (GPT-5 family etc.).

    Skydive itself is a ChatGPT app feature; when OpenAI exposes it (or a realtime
    computer-control API) to developers, it becomes another class like this one."""

    def __init__(self, model: str = "gpt-5", base_url: str | None = None,
                 api_key_env: str = "OPENAI_API_KEY", reasoning_effort: str | None = "low",
                 max_output_tokens: int = 2000, image_detail: str = "low"):
        self.client = _client(base_url, api_key_env)
        self.model, self.effort = model, reasoning_effort
        self.max_tokens, self.detail = max_output_tokens, image_detail

    def act(self, prompt, obs):
        inp = []
        for t in prompt.turns:
            if t.role == "assistant":
                inp.append({"role": "assistant", "content": t.text})
                continue
            content = [{"type": "input_text", "text": t.text}]
            for name, img in t.images.items():
                content.append({"type": "input_text", "text": f"[camera: {name}]"})
                content.append({"type": "input_image", "detail": self.detail,
                                "image_url": f"data:image/jpeg;base64,{jpeg_b64(img)}"})
            inp.append({"role": "user", "content": content})
        kw = {"reasoning": {"effort": self.effort}} if self.effort else {}
        r = self.client.responses.create(model=self.model, instructions=prompt.system, input=inp,
                                         max_output_tokens=self.max_tokens, **kw)
        usage = r.usage.model_dump() if getattr(r, "usage", None) else {}
        return r.output_text, usage


@register("model", "openai_compatible")
class OpenAICompatible(Model):
    """Any server speaking the OpenAI Chat Completions format: Qwen (DashScope),
    vLLM / SGLang / LMDeploy on a school GPU cluster, Ollama or LM Studio on your PC."""

    def __init__(self, model: str, base_url: str, api_key_env: str | None = None,
                 max_tokens: int = 1000, temperature: float | None = 0.2,
                 image_detail: str = "low", extra_body: dict | None = None):
        self.client = _client(base_url, api_key_env)
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.detail, self.extra_body = image_detail, extra_body or {}

    def act(self, prompt, obs):
        msgs = [{"role": "system", "content": prompt.system}]
        for t in prompt.turns:
            if t.role == "assistant" or not t.images:
                msgs.append({"role": t.role, "content": t.text})
                continue
            content = [{"type": "text", "text": t.text}]
            for name, img in t.images.items():
                content.append({"type": "text", "text": f"[camera: {name}]"})
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{jpeg_b64(img)}", "detail": self.detail}})
            msgs.append({"role": "user", "content": content})
        kw = {"temperature": self.temperature} if self.temperature is not None else {}
        r = self.client.chat.completions.create(model=self.model, messages=msgs,
                                                max_tokens=self.max_tokens,
                                                extra_body=self.extra_body or None, **kw)
        usage = r.usage.model_dump() if getattr(r, "usage", None) else {}
        return r.choices[0].message.content or "", usage
