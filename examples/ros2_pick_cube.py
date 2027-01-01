"""Finds the red cube in the top camera's picture and lifts it: a ROS 2 program for
`skydive run action_space=ros2_code model=program_file perception.cameras=[front,top]`.

It knows nothing about the cube's true position; it uses the picture, the camera's
calibration and the fact that the table top is at z = 0.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import CameraInfo, Image
from skydive_interfaces.action import Gripper, Move

CUBE = 0.04      # edge length [m]


class Robot(Node):
    def __init__(self):
        super().__init__("pick_cube")
        self._move = ActionClient(self, Move, "/move")
        self._grip = ActionClient(self, Gripper, "/gripper")
        self._move.wait_for_server()
        self._grip.wait_for_server()

    def _run(self, client, goal):
        sent = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, sent)
        result = sent.result().get_result_async()
        rclpy.spin_until_future_complete(self, result)
        return result.result().result

    def move(self, x, y, z, rotate_deg=0.0):
        r = self._run(self._move, Move.Goal(position=Point(x=float(x), y=float(y), z=float(z)),
                                            rotate_deg=float(rotate_deg)))
        print(f"move to {x:.3f} {y:.3f} {z:.3f}: {r.message}")
        return r.success

    def gripper(self, close):
        r = self._run(self._grip, Gripper.Goal(close=close))
        print("close" if close else "open", "- touching:", r.touching)
        return r.touching

    def latest(self, kind, topic):
        ok, msg = wait_for_message(kind, self, topic, time_to_wait=10.0)
        if not ok:
            raise RuntimeError("nothing received on " + topic)
        return msg


def rotation(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def find_red(robot, camera="top"):
    """Centre (x, y) of the red cube and the turn that lines the fingers up with its sides."""
    img = robot.latest(Image, f"/camera/{camera}/image_raw")
    k = np.array(robot.latest(CameraInfo, f"/camera/{camera}/camera_info").k).reshape(3, 3)
    pose = robot.latest(PoseStamped, f"/camera/{camera}/pose").pose
    rgb = np.frombuffer(bytes(img.data), np.uint8).reshape(img.height, img.width, 3).astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v, u = np.nonzero((r > 90) & (r > 2 * g) & (r > 2 * b))
    if len(u) < 20:
        raise RuntimeError("no red cube in the picture")
    # every red pixel as a point on the cube's upper face
    rays = np.linalg.inv(k) @ np.vstack([u + 0.5, v + 0.5, np.ones(len(u))])
    rays = rotation(pose.orientation) @ rays
    cam = np.array([pose.position.x, pose.position.y, pose.position.z])
    xy = cam[:2, None] + rays[:2] * (CUBE - cam[2]) / rays[2]
    # the turn at which the bounding box is smallest is the cube's own
    turns = np.arange(-45, 45, 1.0)
    areas = []
    for t in np.radians(turns):
        c, s = np.cos(t), np.sin(t)
        areas.append(np.prod(np.ptp(np.array([[c, s], [-s, c]]) @ xy, axis=1)))
    return xy.mean(axis=1), turns[int(np.argmin(areas))]


rclpy.init()
robot = Robot()
robot.gripper(False)
robot.move(0.35, -0.38, 0.40)      # out of the top camera's view
(x, y), turn = find_red(robot)
print(f"red cube at x={x:.3f} y={y:.3f}, turned {turn:.0f} degrees")
robot.move(x, y, 0.15, rotate_deg=turn)
robot.move(x, y, 0.02)
if not robot.gripper(True):
    robot.gripper(False)
    robot.move(x, y, 0.15)
    raise SystemExit("the gripper closed on nothing")
robot.move(x, y, 0.20)
