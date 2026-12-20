"""Logs servo/state transitions, the GT object pose and the joints until DONE/FAILED or timeout.
Prints one RESULT json line. Same fields as scripts/a4_ros_check.py writes for the replay."""
import json
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class Rec(Node):
    def __init__(self):
        super().__init__('recorder')
        self.state, self.pose, self.q, self.log = None, None, None, []
        self.z0, self.zmax = None, None
        self.create_subscription(String, 'servo/state', self.on_state, 10)
        self.create_subscription(PoseStamped, 'sim/object_pose', self.on_pose, 10)
        self.create_subscription(JointState, 'joint_states', self.on_joints, 10)

    def t(self):
        s = self.pose.header.stamp if self.pose else None
        return s.sec + s.nanosec * 1e-9 if s else None

    def on_joints(self, m):
        self.q = list(m.position)

    def on_pose(self, m):
        self.pose = m
        z = m.pose.position.z
        self.z0 = z if self.z0 is None else self.z0
        self.zmax = z if self.zmax is None else max(self.zmax, z)

    def on_state(self, m):
        if m.data != self.state:
            self.log.append(dict(state=m.data, t=self.t(), q=self.q))
            self.state = m.data


rclpy.init()
n = Rec()
t0 = time.time()
while rclpy.ok() and n.state not in ('DONE', 'FAILED') and time.time() - t0 < float(sys.argv[1]):
    rclpy.spin_once(n, timeout_sec=0.1)
t1 = time.time()
while time.time() - t1 < 3:
    rclpy.spin_once(n, timeout_sec=0.1)
p = n.pose.pose.position if n.pose else None
print('RESULT', json.dumps(dict(final_state=n.state or 'NONE', wall_s=round(t1 - t0, 1),
                                obj_z0=n.z0, obj_zmax=n.zmax,
                                final_obj=[p.x, p.y, p.z] if p else None, transitions=n.log)),
      flush=True)
