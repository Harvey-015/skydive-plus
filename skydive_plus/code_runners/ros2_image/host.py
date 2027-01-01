"""Runs inside the container: the ROS 2 side of the platform, and the program's parent process.

The platform sends this file when it starts the container, so the image only has to be rebuilt
when the ROS interfaces change. Messages travel over stdin/stdout, which is the container's
only connection: 4 bytes JSON length, 4 bytes data length, JSON, data.
"""
import array
import itertools
import json
import math
import os
import signal
import struct
import subprocess
import sys
import threading

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from skydive_interfaces.action import Gripper, Move
from std_msgs.msg import Bool

KEEP_OUTPUT = 4000          # characters of program output that are passed on

_in = sys.stdin.buffer
_out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)               # stray prints must not mix with the messages
_send_lock = threading.Lock()


def send(**msg):
    data = json.dumps(msg).encode()
    with _send_lock:
        _out.write(struct.pack(">II", len(data), 0) + data)
        _out.flush()


def receive():
    head = _in.read(8)
    if len(head) < 8:
        return None, b""
    n, m = struct.unpack(">II", head)
    return json.loads(_in.read(n)), _in.read(m)


class Bridge(Node):
    def __init__(self, arms, cameras):
        super().__init__("skydive")
        self.ids = itertools.count(1)
        self.waiting = {}                 # request id -> [event, answer]
        group = ReentrantCallbackGroup()
        self.joints = self.create_publisher(JointState, "/joint_states", 1)
        self.tcp, self.touch, self.servers = {}, {}, []
        for a in arms:
            ns = f"/{a}" if a else ""
            self.tcp[a] = self.create_publisher(PoseStamped, f"{ns}/tcp_pose", 1)
            self.touch[a] = self.create_publisher(Bool, f"{ns}/touching", 1)
            for kind, name, run in ((Move, "move", self.move), (Gripper, "gripper", self.gripper)):
                self.servers.append(ActionServer(
                    self, kind, f"{ns}/{name}", lambda h, a=a, run=run: run(a, h),
                    cancel_callback=lambda h: CancelResponse.ACCEPT, callback_group=group))
        self.cams = {c: (self.create_publisher(Image, f"/camera/{c}/image_raw", 1),
                         self.create_publisher(CameraInfo, f"/camera/{c}/camera_info", 1),
                         self.create_publisher(PoseStamped, f"/camera/{c}/pose", 1)) for c in cameras}
        self.wanted = []
        self.create_timer(0.1, self.check_cameras)

    def check_cameras(self):
        now = [c for c, pubs in self.cams.items() if any(p.get_subscription_count() for p in pubs)]
        if now != self.wanted:
            self.wanted = now
            send(op="cameras", names=now)

    # ------------------------------------------------------------- requests
    def ask(self, handle, **request):
        i = next(self.ids)
        done = threading.Event()
        self.waiting[i] = [done, {"success": False, "message": "no answer"}]
        send(id=i, **request)
        cancelled = False
        while not done.wait(0.02):
            if handle.is_cancel_requested and not cancelled:
                cancelled = True
                send(op="cancel", id=i)
        answer = self.waiting.pop(i)[1]
        if handle.is_cancel_requested:
            handle.canceled()
        elif answer["success"]:
            handle.succeed()
        else:
            handle.abort()
        return answer

    def move(self, arm, handle):
        g = handle.request
        a = self.ask(handle, op="move", arm=arm, pos=[g.position.x, g.position.y, g.position.z],
                     rotate_deg=g.rotate_deg, duration=g.duration)
        r = Move.Result(success=a["success"], message=a["message"])
        r.position.x, r.position.y, r.position.z = map(float, a.get("pos", [math.nan] * 3))
        return r

    def gripper(self, arm, handle):
        a = self.ask(handle, op="gripper", arm=arm, close=handle.request.close)
        return Gripper.Result(success=a["success"], message=a["message"],
                              touching=a.get("touching", False))

    def answered(self, msg):
        if (w := self.waiting.get(msg["id"])):
            w[1] = msg
            w[0].set()

    # ------------------------------------------------------------- state and pictures
    def _stamp(self, header, t, frame="world"):
        header.frame_id = frame
        header.stamp.sec, header.stamp.nanosec = int(t), int(t % 1 * 1e9)

    def _pose(self, t, pos, quat):
        m = PoseStamped()
        self._stamp(m.header, t)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = pos
        o = m.pose.orientation
        o.x, o.y, o.z, o.w = quat
        return m

    def state(self, msg):
        js = JointState()
        self._stamp(js.header, msg["t"])
        for name, a in msg["arms"].items():
            js.name += [f"{name}_joint{i}" if name else f"joint{i}" for i in range(1, len(a["q"]) + 1)]
            js.position.extend(a["q"])
            self.tcp[name].publish(self._pose(msg["t"], a["pos"], a["quat"]))
            self.touch[name].publish(Bool(data=a["touching"]))
        self.joints.publish(js)

    def image(self, msg, data):
        img, info, pose = self.cams[msg["camera"]]
        h, w, view = msg["height"], msg["width"], msg["view"]
        frame = f"camera_{msg['camera']}"
        if view:                          # before the picture, so that it is there when needed
            f = h / 2 / math.tan(view["fovy"] / 2)
            m = CameraInfo(height=h, width=w, distortion_model="plumb_bob", d=[0.0] * 5,
                           k=[f, 0.0, w / 2, 0.0, f, h / 2, 0.0, 0.0, 1.0],
                           r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                           p=[f, 0.0, w / 2, 0.0, 0.0, f, h / 2, 0.0, 0.0, 0.0, 1.0, 0.0])
            self._stamp(m.header, msg["t"], frame)
            info.publish(m)
            pose.publish(self._pose(msg["t"], view["pos"], view["quat"]))
        m = Image(height=h, width=w, encoding="rgb8", step=3 * w)
        m.data = array.array("B", data)
        self._stamp(m.header, msg["t"], frame)
        img.publish(m)


class Program:
    """One running program and everything it has started."""

    def __init__(self, run, code, timeout):
        self.why = ""
        path = f"/tmp/program_{run}.py"
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        self.proc = subprocess.Popen([sys.executable, "-u", path], cwd="/tmp", stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.timer = threading.Timer(timeout, self.stop, [f"it ran longer than {timeout:g} seconds"])
        self.timer.daemon = True
        self.timer.start()
        threading.Thread(target=self.watch, args=(run,), daemon=True).start()

    def stop(self, why):
        if self.proc.poll() is None:
            self.why = self.why or why
            self.kill_all()

    @staticmethod
    def kill_all():
        """Everything in the container except this process and init, so nothing lives on."""
        try:
            os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def watch(self, run):
        tail = b""

        def read():
            nonlocal tail
            while (chunk := self.proc.stdout.read1(65536)):
                tail = (tail + chunk)[-4 * KEEP_OUTPUT:]

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        code = self.proc.wait()
        self.timer.cancel()
        self.kill_all()                   # children it left behind; also closes the pipe
        reader.join(timeout=2)
        text = tail.decode("utf-8", "replace")
        if len(text) > KEEP_OUTPUT:
            text = "..." + text[-KEEP_OUTPUT:]
        send(op="exit", run=run, code=None if self.why else code, output=text, why=self.why)


def main():
    first, _ = receive()
    rclpy.init()
    bridge = Bridge(first["arms"], first["cameras"])
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(bridge)
    threading.Thread(target=executor.spin, daemon=True).start()
    send(op="ready")
    program = None
    while True:
        msg, data = receive()
        if msg is None:                   # the platform is gone
            os._exit(0)
        op = msg["op"]
        if op == "state":
            bridge.state(msg)
        elif op == "image":
            bridge.image(msg, data)
        elif op == "answer":
            bridge.answered(msg)
        elif op == "run":
            for waiting in list(bridge.waiting.values()):    # requests of the last program
                waiting[0].set()
            program = Program(msg["run"], msg["code"], msg["timeout"])
        elif op == "stop" and program:
            program.stop(msg["why"])


main()
