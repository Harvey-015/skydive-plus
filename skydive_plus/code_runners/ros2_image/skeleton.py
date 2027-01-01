import rclpy
from geometry_msgs.msg import Point
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import CameraInfo, Image
from geometry_msgs.msg import PoseStamped
from skydive_interfaces.action import Gripper, Move


class Robot(Node):
    def __init__(self, arm=""):          # two-arm robots: arm="/left" or "/right"
        super().__init__("program" + arm.replace("/", "_"))
        self._move = ActionClient(self, Move, arm + "/move")
        self._grip = ActionClient(self, Gripper, arm + "/gripper")
        self._move.wait_for_server()
        self._grip.wait_for_server()

    def _run(self, client, goal):
        sent = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, sent)
        result = sent.result().get_result_async()
        rclpy.spin_until_future_complete(self, result)
        return result.result().result

    def move(self, x, y, z, rotate_deg=0.0, duration=0.0):
        r = self._run(self._move, Move.Goal(position=Point(x=float(x), y=float(y), z=float(z)),
                                            rotate_deg=float(rotate_deg), duration=float(duration)))
        print("move", (x, y, z), "->", r.success, r.message)
        return r

    def gripper(self, close):
        r = self._run(self._grip, Gripper.Goal(close=close))
        print("close" if close else "open", "-> touching:", r.touching)
        return r.touching

    def latest(self, kind, topic):       # e.g. robot.latest(Image, "/camera/top/image_raw")
        ok, msg = wait_for_message(kind, self, topic, time_to_wait=10.0)
        if not ok:
            raise RuntimeError("nothing received on " + topic)
        return msg


rclpy.init()
robot = Robot()
pose = robot.latest(PoseStamped, "/tcp_pose").pose.position
robot.move(pose.x, pose.y, pose.z + 0.05)
