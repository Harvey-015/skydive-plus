"""Download the robot models used by the configs (MuJoCo Menagerie).

Each model keeps its own licence, saved next to it as LICENSE:
    franka_emika_panda     Apache-2.0
    universal_robots_ur5e  BSD-3-Clause
    agilex_piper           MIT
    aloha                  BSD-3-Clause

    python scripts/fetch_assets.py            # all of them
    python scripts/fetch_assets.py agilex_piper
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "google-deepmind/mujoco_menagerie"
COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"   # pinned for reproducibility
DEFAULT = ["franka_emika_panda", "universal_robots_ur5e", "agilex_piper", "aloha"]
DEST = Path(__file__).resolve().parents[1] / "assets" / "menagerie"


def get(url: str) -> bytes:
    headers = {"User-Agent": "skydive-plus-fetch"}
    if url.startswith("https://api.github.com") and os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"   # higher rate limit in CI
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main(names: list[str]) -> None:
    tree = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"))
    files = [t["path"] for t in tree["tree"] if t["type"] == "blob"
             and t["path"].split("/")[0] in names and not t["path"].endswith(".png")]
    todo = [p for p in files if not (DEST / p).exists()]
    print(f"{len(files)} files, {len(todo)} to download -> {DEST}")

    def fetch(p):
        out = DEST / p
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{p}"))

    with ThreadPoolExecutor(8) as ex:
        for i, _ in enumerate(ex.map(fetch, todo), 1):
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
    print("done")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
