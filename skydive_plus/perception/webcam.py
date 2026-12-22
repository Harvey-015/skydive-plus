from __future__ import annotations

import threading
import time

import numpy as np

from .base import Perception


class Webcam(Perception):
    """Frames from a real camera, or from a video file / stream URL standing in for one
    (needs OpenCV: ``pip install opencv-python``).

    A background thread keeps reading so the newest frame is always at hand: the model
    and the Web UI see what the camera sees now, not a frame from the driver's buffer.
    Sim cameras can be added next to it (``also_sim_cameras``).

    A later milestone adds a reconstruction module that turns these frames into sim
    objects; for now the frame goes to the model as it is.
    """

    def __init__(self, device: int | str = 0, width: int = 640, height: int = 480,
                 name: str = "webcam", also_sim_cameras: list[str] = (), fps: float = 30.0,
                 loop: bool = True, open_timeout: float = 5.0):
        import cv2
        self.cv2 = cv2
        self.source = device
        self.is_file = isinstance(device, str) and not device.isdigit() and "://" not in device
        self.cap = cv2.VideoCapture(int(device) if isinstance(device, str) and device.isdigit() else device)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera/video {device!r}")
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.name = name
        self.sim_cams = list(also_sim_cameras)
        self.width, self.height = width, height
        self.fps = fps
        self.loop = loop
        self._frame: np.ndarray | None = None
        self.frames_read = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._grab, daemon=True)
        self._thread.start()
        t0 = time.monotonic()
        while self._frame is None and time.monotonic() - t0 < open_timeout:
            time.sleep(0.01)
        if self._frame is None:
            self.close()
            raise RuntimeError(f"no frame from camera/video {device!r} within {open_timeout}s")

    @property
    def names(self) -> list[str]:
        return [self.name]

    def _grab(self):
        period = 1.0 / self.fps if self.fps > 0 else 0.0
        while not self._stop.is_set():
            t0 = time.monotonic()
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file and self.loop:
                    self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.05)
                continue
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = self.cv2.resize(frame, (self.width, self.height))
            rgb = np.ascontiguousarray(frame[:, :, ::-1])      # OpenCV gives BGR
            with self._lock:
                self._frame = rgb
                self.frames_read += 1
            if self.is_file and period:                       # play files at their pace
                time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def latest(self, name: str | None = None) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def capture(self, sim):
        out = {}
        frame = self.latest()
        if frame is not None:
            out[self.name] = frame
        for c in self.sim_cams:
            out[c] = sim.render(c, self.width, self.height)
        return out

    def close(self):
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1)
        self.cap.release()
