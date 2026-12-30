"""R1 sim_node: owns MuJoCo (panda_core.eval.split.SimServer). Answers /sim/request with
/sim/response (std_msgs/String, JSON {"id", "op", "args"} -> {"id", "r"} or {"id", "error"}) and
publishes /joint_states after every tick. The simulation advances only on a "tick" request."""
import json

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from panda_core.eval.split import SimServer
from panda_core.sim.scene import ARM_JOINTS

QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)


class SimNode(Node):
    def __init__(self):
        super().__init__("sim_node")
        self.server = SimServer()
        self.server.tick_hook = self._joint_states
        self.resp = self.create_publisher(String, "/sim/response", QOS)
        self.js = self.create_publisher(JointState, "/joint_states", 10)
        self.create_subscription(String, "/sim/request", self._on_request, QOS)
        self.done = False

    def _joint_states(self, robot):
        m = JointState()
        m.header.stamp.sec = int(robot.time)
        m.header.stamp.nanosec = int(round((robot.time % 1) * 1e9)) % 1_000_000_000
        m.name = list(ARM_JOINTS) + ["finger_joint1"]
        m.position = [float(x) for x in robot.q()] + [robot.finger()]
        self.js.publish(m)

    def _on_request(self, msg):
        req = json.loads(msg.data)
        if req["op"] == "shutdown":
            self.done = True
            out = dict(id=req["id"], r={})
        else:
            try:
                out = dict(id=req["id"], r=self.server.handle(req["op"], req["args"]))
            except Exception as e:                 # reported to the caller, which stops
                out = dict(id=req["id"], error=f"{type(e).__name__}: {e}")
        self.resp.publish(String(data=json.dumps(out)))


def main():
    rclpy.init()
    n = SimNode()
    while rclpy.ok() and not n.done:
        rclpy.spin_once(n, timeout_sec=0.5)
    n.destroy_node()
    rclpy.shutdown()
