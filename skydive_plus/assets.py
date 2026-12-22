"""Locate robot model files. Menagerie models are fetched once by scripts/fetch_assets.py."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = Path(os.environ.get("SKYDIVE_ASSETS", ROOT / "assets"))


def asset_path(rel: str) -> Path:
    p = Path(rel)
    if not p.is_absolute():
        p = ASSET_DIR / rel
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing. Run `python scripts/fetch_assets.py` once to download robot models."
        )
    return p
