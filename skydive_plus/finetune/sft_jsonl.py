from __future__ import annotations

import json
from pathlib import Path

from ..core.registry import register
from .base import Exporter


@register("finetune", "sft_jsonl")
class SFTJsonl(Exporter):
    """One chat sample per decision: system + (state text, image paths) -> reply.
    Works as input for LoRA fine-tuning of a VLM (e.g. Qwen-VL with LLaMA-Factory/ms-swift).

    only_success keeps decisions from successful episodes (simple behaviour cloning)."""

    def __init__(self, only_success: bool = True):
        self.only_success = only_success

    def export(self, run_dirs, out):
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(out, "w", encoding="utf-8") as f:
            for d in map(Path, run_dirs):
                summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
                if self.only_success and not summary.get("success"):
                    continue
                for line in (d / "decisions.jsonl").read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    if r.get("error"):
                        continue
                    f.write(json.dumps({
                        "messages": [
                            {"role": "system", "content": summary.get("system_prompt", "")},
                            {"role": "user", "content": r["prompt_text"]},
                            {"role": "assistant", "content": r["raw"]},
                        ],
                        "images": [str((d / p).resolve()) for p in r.get("images", {}).values()],
                    }, ensure_ascii=False) + "\n")
                    n += 1
        return n
