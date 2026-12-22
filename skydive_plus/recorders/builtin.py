from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import yaml

from ..core.registry import register
from .base import Recorder


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.round(5).tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def _new_dir(root: Path, name: str) -> Path:
    """Create a folder nobody else uses. Model names may hold characters that Windows does
    not allow in file names (``qwen2.5vl:7b``), and runs may start in the same second."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).rstrip(". ")
    n = 1
    while True:
        path = root / (name if n == 1 else f"{name}_{n}")
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            n += 1


@register("recorder", "none")
class NoRecorder(Recorder):
    def finish(self, summary):
        return None


@register("recorder", "episode_dir")
class EpisodeDir(Recorder):
    """runs/<time>_<model>/: config.yaml, decisions.jsonl, frames of each decision
    (what the model saw), video.mp4 of the whole episode, summary.json."""

    def __init__(self, root: str = "runs", video: bool = True, video_camera: str = "front",
                 video_fps: int = 20, save_decision_images: bool = True):
        self.root = Path(root)
        self.video, self.video_cam, self.fps = video, video_camera, video_fps
        self.save_imgs = save_decision_images

    def start(self, config, meta):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = _new_dir(self.root, f"{stamp}_{meta.get('model', 'run')}")
        (self.dir / "frames").mkdir()
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                                              encoding="utf-8")
        self._log = open(self.dir / "decisions.jsonl", "w", encoding="utf-8")
        self._writer = None
        self._next_t = 0.0
        self._n = 0

    def wants_frame(self, t):
        return self.video_cam if self.video and t >= self._next_t else None

    def frame(self, t, images):
        img = images.get(self.video_cam)
        if not self.video or img is None:
            return
        self._next_t = t + 1.0 / self.fps
        if self._writer is None:
            try:
                import imageio.v2 as imageio
                self._writer = imageio.get_writer(self.dir / "video.mp4", fps=self.fps,
                                                  macro_block_size=8)
            except Exception:  # imageio-ffmpeg missing: skip video, keep everything else
                self.video = False
                return
        self._writer.append_data(img)

    def decision(self, record, images):
        from PIL import Image
        files = {}
        if self.save_imgs:
            for name, img in images.items():
                f = f"frames/{self._n:05d}_{name}.jpg"
                Image.fromarray(img).save(self.dir / f, quality=85)
                files[name] = f
        record = dict(record, images=files, index=self._n)
        self._log.write(json.dumps(record, default=_jsonable, ensure_ascii=False) + "\n")
        self._log.flush()
        self._n += 1

    def finish(self, summary):
        self._log.close()
        if self._writer is not None:
            self._writer.close()
        (self.dir / "summary.json").write_text(json.dumps(summary, default=_jsonable, indent=2,
                                                          ensure_ascii=False), encoding="utf-8")
        return str(self.dir)
