from __future__ import annotations

from ..core.registry import register
from .base import Model, jpeg_b64


@register("model", "anthropic")
class Claude(Model):
    """Claude via the official Anthropic SDK (vision input).

    Credentials: `ant auth login`, or set ANTHROPIC_API_KEY.
    Low effort by default: control loops want fast replies. Server-side fallbacks are
    on, so a refused request is retried on a fallback model instead of stalling the arm."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low",
                 max_tokens: int = 4000, fallbacks: bool = True, base_url: str | None = None):
        import anthropic
        # base_url: None = the Anthropic API (or ANTHROPIC_BASE_URL); set it for a gateway/proxy
        self.client = anthropic.Anthropic(base_url=base_url) if base_url else anthropic.Anthropic()
        self.model, self.effort, self.max_tokens, self.fallbacks = model, effort, max_tokens, fallbacks

    def act(self, prompt, obs):
        messages = []
        for t in prompt.turns:
            if t.role == "assistant":
                messages.append({"role": "assistant", "content": t.text})
                continue
            content = []
            for name, img in t.images.items():
                content.append({"type": "text", "text": f"[camera: {name}]"})
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg", "data": jpeg_b64(img)}})
            content.append({"type": "text", "text": t.text})
            messages.append({"role": "user", "content": content})
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=prompt.system,
                  messages=messages, output_config={"effort": self.effort})
        if self.fallbacks:
            r = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                 fallbacks="default", **kw)
        else:
            r = self.client.messages.create(**kw)
        if r.stop_reason == "refusal":
            raise RuntimeError(f"model refused: {getattr(r, 'stop_details', None)}")
        text = "".join(b.text for b in r.content if b.type == "text")
        return text, {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}
