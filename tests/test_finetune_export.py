"""Recorded runs -> fine-tuning samples (sft_jsonl)."""
from __future__ import annotations

import json
from pathlib import Path

from skydive_plus.core.registry import build


def _run(d: Path, success: bool, n: int = 3, error_at: int | None = None) -> Path:
    d.mkdir(parents=True)
    (d / "frames").mkdir()
    (d / "summary.json").write_text(json.dumps({"success": success, "system_prompt": "SYS"}),
                                    encoding="utf-8")
    lines = []
    for i in range(n):
        img = f"frames/{i:04d}_front.jpg"
        (d / img).write_bytes(b"\xff\xd8fake")
        lines.append(json.dumps({"prompt_text": f"t = {i}", "raw": f'{{"step": {i}}}',
                                 "images": {"front": img},
                                 "error": "parse error" if i == error_at else None}))
    (d / "decisions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def test_sft_export_keeps_good_decisions_of_successful_runs(tmp_path):
    ok = _run(tmp_path / "ok", True, n=3, error_at=1)
    bad = _run(tmp_path / "bad", False, n=2)
    out = tmp_path / "out" / "sft.jsonl"
    n = build("finetune", {"type": "sft_jsonl"}).export([ok, bad], out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert n == len(rows) == 2                         # failed run and errored decision left out
    r = rows[0]
    assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
    assert r["messages"][0]["content"] == "SYS" and r["messages"][2]["content"] == '{"step": 0}'
    assert all(Path(p).exists() for p in r["images"])


def test_sft_export_all_includes_failed_runs(tmp_path):
    bad = _run(tmp_path / "bad", False, n=2)
    n = build("finetune", {"type": "sft_jsonl", "only_success": False}).export([bad], tmp_path / "a.jsonl")
    assert n == 2


def test_cli_export(tmp_path):
    from skydive_plus.cli import main
    ok = _run(tmp_path / "runs" / "ok", True, n=2)
    assert main(["export", str(ok), "--out", str(tmp_path / "e.jsonl")]) == 0
    assert len((tmp_path / "e.jsonl").read_text(encoding="utf-8").splitlines()) == 2
