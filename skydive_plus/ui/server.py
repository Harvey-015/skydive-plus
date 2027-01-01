"""Web UI server.

One worker thread owns the Session (the OpenGL context and the MuJoCo data live there);
HTTP handler threads only read published state (frames, log, status) or hand over
thread-safe commands (stop, new instruction, a panel press).

    skydive ui                       # http://127.0.0.1:8000
    skydive ui model=panel           # you / Skydive / Claude computer use press the buttons
    skydive ui --skydive             # one-screen page made for Skydive: /skydive

/thoughts shows, step by step, what the model saw, its stated reason, the action and the result.
"""
from __future__ import annotations

import ipaddress
import json
import queue
import socket
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from ..core.config import CONFIG_DIR, load_config, read_file
from ..core.session import Session
from .commands import HALT, parse_command, pick_arms, split_reason

STATIC = Path(__file__).parent / "static"
MAX_REASON = 500        # characters

# `skydive ui --skydive`: the arm keeps moving while the operator looks and presses, and the
# run lasts until it is done or stopped
SKYDIVE_PRESET = ["model=panel", "run.mode=realtime", "run.max_time=1800", "run.max_decisions=100000",
                  "run.ui_size=[640, 480]"]


def skydive_preset(config: str | None) -> list[str]:
    """The preset, with a wrist camera in view; a config that already shows one keeps its choice."""
    shown = (read_file(config).get("run") or {}).get("ui_cameras") or [] if config else []
    return SKYDIVE_PRESET + ([] if "gripper" in shown else ["run.ui_cameras=[front, side, gripper]"])

# groups that can be switched from the page
SWITCHABLE = ["model", "arm", "end_effector", "scene", "perception", "action_space",
              "controller", "safety", "compute"]


def _group_selection(config_path: str | None, overrides: list[str]) -> dict[str, str]:
    path = Path(config_path) if config_path else CONFIG_DIR / "default.yaml"
    sel = dict(read_file(path).get("defaults") or {})
    for ov in overrides:
        k, _, v = ov.partition("=")
        if "." not in k and (CONFIG_DIR / k).is_dir():
            sel[k] = v
    return sel


def _merge_overrides(old: list[str], new: list[str]) -> list[str]:
    keys = {o.partition("=")[0] for o in new}
    return [o for o in old if o.partition("=")[0] not in keys] + new


def _arm_names(s: Session) -> list[str]:
    """Names of the arms to choose from; empty for a robot with one arm."""
    return list(s.sim.arms) if s.sim.multi_arm else []


class App:
    def __init__(self, config: str | None, overrides: list[str]):
        self.config_path = config
        self.overrides = list(overrides)
        self.session: Session | None = None
        self.error: str | None = None
        self.summary: dict | None = None
        self.reason = ""                     # stated by the operator, for the next action
        self.cmds: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self.busy = threading.Event()        # a run is in progress
        self.ready = threading.Event()       # first session built (or failed)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------ worker thread
    def _build(self, overrides: list[str]) -> None:
        cfg = load_config(self.config_path, overrides)
        cfg.setdefault("run", {}).setdefault("ui_cameras", ["front", "side"])
        new = Session(cfg)
        new.reset()
        old, self.session = self.session, new
        self.overrides = overrides
        if old:
            old.close()

    def _work(self) -> None:
        try:
            self._build(self.overrides)
        except Exception as e:
            traceback.print_exc()
            self.error = f"could not build the session: {e}"
        self.ready.set()
        while True:
            try:
                cmd, arg = self.cmds.get(timeout=0.1)
            except queue.Empty:
                # idle: keep a real camera's view live (sim views only change when running)
                if self.session and self.session.perception.names:
                    try:
                        self.session._render_ui()
                    except Exception as e:
                        self.error = f"live view failed: {e}"
                continue
            if cmd == "quit":
                break
            try:
                self.error = None
                if cmd == "configure":
                    self._build(_merge_overrides(self.overrides, arg))
                    self.summary = None
                elif cmd == "reset" and self.session:
                    self.session.reset(arg)
                    self.summary = None
                elif cmd == "run" and self.session:
                    self.summary = None
                    self.busy.set()
                    try:
                        self.summary = self.session.run(seed=arg)
                    finally:
                        self.busy.clear()
            except Exception as e:
                traceback.print_exc()
                self.error = f"{cmd} failed: {e}"
        if self.session:
            self.session.close()

    # ------------------------------------------------------------ called by HTTP threads
    def state(self) -> dict:
        s = self.session
        out: dict[str, Any] = {"error": self.error, "summary": self.summary,
                               "selection": _group_selection(self.config_path, self.overrides),
                               "overrides": self.overrides, "running": self.busy.is_set()}
        if s is None:
            return out
        model_type = s.cfg["model"].get("type")
        out.update(
            status=s.status, mode=s.mode, task=s.task, scene_task=s.scene.task,
            custom_task=s.custom_task, cameras=list(s.ui_cameras), live=s.live,
            model=s.cfg["model"].get("model", model_type), model_type=model_type,
            panel=hasattr(s.model, "submit"), program=s.program is not None, decisions=getattr(s, "decisions", 0),
            log=[{k: e.get(k) for k in ("t", "latency", "thought", "raw", "error", "done",
                                         "prompt_text")} for e in list(s.log)[-20:]],
        )
        return out

    def live(self) -> dict:
        """The small part of the state that the /skydive page asks for many times a second."""
        s = self.session
        out: dict[str, Any] = {"error": self.error, "running": self.busy.is_set(), "summary": None}
        if self.summary:
            out["summary"] = {k: self.summary[k] for k in ("reason", "success")}
        if s:
            out.update(task=s.task, cameras=list(s.ui_cameras), live=s.live, pending=s.pending() if out["running"] else 0,
                       notes=s.notes, panel=hasattr(s.model, "submit"))
        return out

    def thoughts(self) -> dict:
        """This run as the /thoughts page shows it."""
        s = self.session
        out: dict[str, Any] = {"error": self.error, "running": self.busy.is_set(), "summary": self.live()["summary"],
                               "reason": self.reason, "steps": []}
        if s:
            thinking = out["running"] and bool(s.status.get("thinking")) and s.think_start is not None
            out.update(task=s.task, model=s.cfg["model"].get("model", s.cfg["model"].get("type")),
                       panel=hasattr(s.model, "submit"),
                       thinking=round(time.monotonic() - s.think_start, 1) if thinking else None,
                       steps=[{**e, "pics": list(e["pics"])} for e in list(s.steps)[-60:]])
        return out

    def step_picture(self, step: str, cam: str) -> bytes | None:
        for e in list(self.session.steps) if self.session else []:
            if str(e["id"]) == step:
                return e["pics"].get(cam)
        return None

    def _take_reason(self, given: Any) -> str:
        """The reason for an action: given with it, or stated just before it."""
        reason = str(given or "").strip()[:MAX_REASON] or self.reason
        self.reason = ""
        return reason

    def options(self) -> dict:
        return {g: sorted(p.stem for p in (CONFIG_DIR / g).glob("*.yaml")) for g in SWITCHABLE}

    def command(self, cmd: str, body: dict) -> tuple[int, dict]:
        s = self.session
        if cmd == "stop":
            if s:
                s.stop()
            return 200, {"ok": True}
        if cmd == "instruction":
            if not s:
                return 409, {"error": "no session"}
            s.set_task(str(body.get("text", "")))
            return 200, {"ok": True, "task": s.task}
        if cmd in ("panel", "command"):
            if not s or not hasattr(s.model, "submit"):
                return 409, {"error": "the panel works when the model is 'panel' (human)"}
            if not self.busy.is_set():
                return 409, {"error": "press Start first"}
        if cmd == "command":
            if s.cfg["action_space"].get("type") != "ee_delta":
                return 409, {"error": "commands need action_space=ee_delta"}
            text, reason = split_reason(str(body.get("text", "")))
            if reason and not text:
                self.reason = reason[:MAX_REASON]
                return 200, {"ok": True}
            try:
                replies = parse_command(text, _arm_names(s), str(body.get("arm") or ""))
            except ValueError as e:
                return 400, {"error": str(e)}
            if any(r is not HALT for r in replies):
                reason = self._take_reason(reason)
            for r in replies:
                if r is HALT:
                    s.halt()
                else:
                    s.model.submit(json.dumps({**r, "thought": reason}))
            return 200, {"ok": True}
        if cmd == "panel":
            reply = body.get("raw")
            if reply is None and s.program:
                return 409, {"error": "the buttons need action_space=ee_delta; send a program instead"}
            if reply is None:
                act = {"move": body.get("move", [0, 0, 0]), "rotate": body.get("rotate", 0),
                       "gripper": body.get("gripper", "keep"), "duration": body.get("duration", 0.5)}
                if names := _arm_names(s):
                    try:
                        chosen = pick_arms(str(body.get("arm") or ""), names)
                    except ValueError as e:
                        return 400, {"error": str(e)}
                    act = {**{n: act for n in chosen}, "duration": act["duration"]}
                reply = json.dumps({"thought": self._take_reason(body.get("thought")), "actions": [act],
                                    "done": bool(body.get("done", False))})
            s.model.submit(str(reply))
            return 200, {"ok": True}
        if self.busy.is_set() and cmd in ("start", "reset", "configure"):
            return 409, {"error": "stop the current run first"}
        if cmd == "start":
            if s and body.get("mode") in ("sync", "realtime"):
                s.mode = body["mode"]
            if s and hasattr(s.model, "clear"):
                s.model.clear()
            self.reason = ""
            self.busy.set()          # so an immediate panel press is accepted
            self.cmds.put(("run", body.get("seed")))
            return 200, {"ok": True}
        if cmd == "reset":
            self.cmds.put(("reset", body.get("seed")))
            return 200, {"ok": True}
        if cmd == "configure":
            ovs = [str(o) for o in body.get("overrides", []) if "=" in str(o)]
            self.cmds.put(("configure", ovs))
            return 200, {"ok": True}
        return 404, {"error": f"unknown command {cmd}"}

    def frame(self, cam: str) -> bytes | None:
        return self.session.ui_frames.get(cam) if self.session else None

    def shutdown(self) -> None:
        if self.session:
            self.session.stop()
        self.cmds.put(("quit", None))
        self.worker.join(timeout=5)


def _trusted_host(header: str | None, bind_host: str) -> bool:
    """Is this Host header one the user would type, not a web site's domain name?

    A hostile site can point its own domain at this machine (DNS rebinding), but it cannot
    use a bare IP address, ``localhost`` or this computer's name.
    """
    try:
        name = (urlsplit("//" + (header or "")).hostname or "").lower()
    except ValueError:
        return False
    if not name:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pc = socket.gethostname().lower()
        return name in {"localhost", pc, pc + ".local", bind_host.lower()}


def make_handler(app: App, bind_host: str = "127.0.0.1"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):      # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def _refusal(self) -> str | None:
            """Why this request may come from another web site, or None if it is ours.

            There is no login, so any page open in the user's browser could otherwise drive
            the arm or point the model (and its API key) at another server.
            """
            host = self.headers.get("Host")
            if not _trusted_host(host, bind_host):
                return "unknown Host; open the UI by IP address, localhost or this computer's name"
            origin = self.headers.get("Origin")
            if origin is not None and urlsplit(origin).netloc.lower() != host.lower():
                return "cross-origin request refused"
            # other sites cannot send JSON without a CORS preflight, which is never granted
            if self.command == "POST" and self.headers.get_content_type() != "application/json":
                return "Content-Type must be application/json"
            return None

        def _discard_body(self) -> None:
            """Read and drop the body of a refused request. Closing with unread data resets
            the connection, and Windows then often drops the reply before it is read."""
            self.close_connection = True
            length = self.headers.get("Content-Length") or ""
            try:
                self.connection.settimeout(1)
                self.rfile.read(min(int(length), 65536) if length.isdecimal() else 0)
            except OSError:
                pass                  # it never came: refuse anyway

        def do_GET(self):
            refusal = self._refusal()
            if refusal:
                return self._json(403, {"error": refusal})
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/skydive":
                self._send(200, (STATIC / "skydive.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/thoughts":
                self._send(200, (STATIC / "thoughts.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/thoughts":
                self._json(200, app.thoughts())
            elif path == "/api/live":
                self._json(200, app.live())
            elif path == "/api/state":
                self._json(200, app.state())
            elif path == "/api/options":
                self._json(200, app.options())
            elif path.startswith(("/frame/", "/step/")) and path.endswith(".jpg"):
                kind, _, name = unquote(path[1:-4]).partition("/")
                img = app.frame(name) if kind == "frame" else app.step_picture(*name.partition("/")[::2])
                if img is None:
                    self._json(404, {"error": "no frame"})
                else:
                    self._send(200, img, "image/jpeg")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            refusal = self._refusal()
            if refusal:
                self._discard_body()
                return self._json(403, {"error": refusal})
            path = self.path.split("?")[0]
            if not path.startswith("/api/"):
                self._discard_body()
                return self._json(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": "body must be JSON"})
            code, out = app.command(path[len("/api/"):], body if isinstance(body, dict) else {})
            self._json(code, out)

    return Handler


def serve(config: str | None, overrides: list[str], host: str = "127.0.0.1", port: int = 8000,
          page: str = "", open_browser: bool = False):
    app = App(config, overrides)
    httpd = ThreadingHTTPServer((host, port), make_handler(app, host))
    port = httpd.server_address[1]
    print(f"skydive UI on http://{host}:{port}/{page}  (Ctrl+C to quit)")
    if open_browser:
        import webbrowser
        shown = "127.0.0.1" if host == "0.0.0.0" else host
        threading.Timer(0.5, webbrowser.open, [f"http://{shown}:{port}/{page}"]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        app.shutdown()
