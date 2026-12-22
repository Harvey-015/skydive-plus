"""Command line entry point (`skydive`).

  skydive list                               # every module kind and its implementations
  skydive show model=claude arm=piper        # print the merged config of an experiment
  skydive run                                # one episode, headless
  skydive run --viewer arm=ur5e              # with the MuJoCo window
  skydive eval --episodes 10 model=qwen      # success rate over several seeds
  skydive export runs/* --out exports/sft.jsonl
  skydive ui model=panel                     # Web UI on http://127.0.0.1:8000
  skydive ui --skydive                       # page for ChatGPT Skydive to operate the arm
  skydive ui --config configs/aloha.yaml model=panel     # two arms (ALOHA 2)
  skydive bench --models scripted,claude --scenes tabletop_pick,tabletop_stack
                                             # success-rate table: models x tasks
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="skydive")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list module kinds and their implementations")
    sh = sub.add_parser("show", help="print the merged config")
    sh.add_argument("overrides", nargs="*", help="group=name or dotted.key=value")
    sh.add_argument("--config", default=None)
    for name in ("run", "eval"):
        p = sub.add_parser(name, help="one episode" if name == "run" else "several episodes")
        p.add_argument("overrides", nargs="*", help="group=name or dotted.key=value")
        p.add_argument("--config", default=None)
        if name == "run":
            p.add_argument("--viewer", action="store_true", help="open the MuJoCo window")
            p.add_argument("--seed", type=int, default=None)
        else:
            p.add_argument("--episodes", type=int, default=5)
    be = sub.add_parser("bench", help="compare models on several tasks (markdown table)")
    be.add_argument("overrides", nargs="*", help="group=name or dotted.key=value, applied to every run")
    be.add_argument("--config", default=None)
    be.add_argument("--models", default="scripted", help="comma-separated configs/model names")
    be.add_argument("--scenes", default="tabletop_pick,tabletop_place,tabletop_stack,tabletop_sort,tabletop_push",
                    help="comma-separated configs/scene names")
    be.add_argument("--episodes", type=int, default=5)
    be.add_argument("--out", default="runs", help="folder for bench_<time>.md and .json")
    ui = sub.add_parser("ui", help="Web UI: live frames, instructions, control panel")
    ui.add_argument("overrides", nargs="*", help="group=name or dotted.key=value")
    ui.add_argument("--config", default=None)
    ui.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = this computer only; the UI has no login, so be careful with 0.0.0.0")
    ui.add_argument("--port", type=int, default=8000)
    ui.add_argument("--skydive", action="store_true",
                    help="open the one-screen page that ChatGPT Skydive (or a person) can operate")
    ui.add_argument("--no-browser", action="store_true", help="with --skydive: only print the address")
    ex = sub.add_parser("export", help="turn recorded runs into a training set")
    ex.add_argument("runs", nargs="+")
    ex.add_argument("--out", default="exports/sft.jsonl")
    ex.add_argument("--format", default="sft_jsonl")
    ex.add_argument("--all", action="store_true", help="include failed episodes")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        from .core.registry import KINDS, available
        for kind in KINDS:
            names = available(kind)
            print(f"{kind:13s} {', '.join(names) if names else '(none yet)'}")
    elif a.cmd == "show":
        from .core.config import load_config
        print(yaml.safe_dump(load_config(a.config, a.overrides), allow_unicode=True, sort_keys=False))
    elif a.cmd in ("run", "eval"):
        return _run(a)
    elif a.cmd == "bench":
        return _bench(a)
    elif a.cmd == "ui":
        from .ui.server import serve, skydive_preset
        if a.skydive:
            serve(a.config, skydive_preset(a.config) + a.overrides, a.host, a.port, page="skydive",
                  open_browser=not a.no_browser)
        else:
            serve(a.config, a.overrides, a.host, a.port)
    elif a.cmd == "export":
        from .core.registry import build
        exporter = build("finetune", {"type": a.format, "only_success": not a.all})
        dirs = [Path(r) for r in a.runs if (Path(r) / "summary.json").exists()]
        print(f"{exporter.export(dirs, Path(a.out))} samples -> {a.out}")
    return 0


def _run(a) -> int:
    import json

    from .core.config import load_config
    from .core.session import Session
    cfg = load_config(a.config, a.overrides)
    if not getattr(a, "viewer", False):
        cfg.setdefault("run", {})["ui_cameras"] = []      # headless: no UI frames, no pacing
    s = Session(cfg)
    try:
        if a.cmd == "run":
            r = s.run(seed=a.seed, viewer=a.viewer)
            print(json.dumps({k: v for k, v in r.items() if k != "system_prompt"},
                             indent=2, ensure_ascii=False))
            return 0 if r["success"] else 1
        results = []
        for ep in range(a.episodes):
            r = s.run(seed=ep)
            results.append(r)
            print(f"episode {ep}: {r['reason']:14s} success={r['success']} "
                  f"decisions={r['decisions']} mean_latency={r['mean_latency']}s")
        print(f"success rate {sum(r['success'] for r in results) / len(results):.0%} "
              f"over {len(results)} episodes")
        return 0
    finally:
        s.close()


def _bench(a) -> int:
    import json
    import time

    from .core.config import load_config
    from .core.session import Session
    models = [m for m in a.models.split(",") if m]
    scenes = [s for s in a.scenes.split(",") if s]
    rows = []
    for model in models:
        for scene in scenes:
            cfg = load_config(a.config, [f"model={model}", f"scene={scene}", *a.overrides])
            cfg.setdefault("run", {})["ui_cameras"] = []
            s = Session(cfg)
            try:
                res = [s.run(seed=ep) for ep in range(a.episodes)]
            finally:
                s.close()
            lat = [r["mean_latency"] for r in res if r["mean_latency"] is not None]
            row = {"model": model, "scene": scene, "episodes": len(res),
                   "success": sum(bool(r["success"]) for r in res),
                   "mean_decisions": round(sum(r["decisions"] for r in res) / len(res), 1),
                   "mean_sim_time": round(sum(r["sim_time"] for r in res) / len(res), 1),
                   "mean_latency": round(sum(lat) / len(lat), 2) if lat else None,
                   "parse_errors": sum(r["parse_errors"] for r in res)}
            rows.append(row)
            print(f"{model:12s} {scene:18s} {row['success']}/{row['episodes']}", flush=True)
    lines = ["| model | task | success | decisions (mean) | sim time s (mean) | latency s (mean) | parse errors |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['model']} | {r['scene']} | {r['success']}/{r['episodes']} | {r['mean_decisions']} | "
              f"{r['mean_sim_time']} | {r['mean_latency']} | {r['parse_errors']} |" for r in rows]
    table = "\n".join(lines)
    print("\n" + table)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / time.strftime("bench_%Y%m%d_%H%M%S")
    stem.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n-> {stem}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
