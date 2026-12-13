"""Pick-and-place state machine: scan, visually servo onto the target, grasp, place.

Runs on simulation time taken from joint_states, so behaviour does not depend
on how fast the simulator is running.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

# Joint targets (7 arm joints) carried over from the original demo
PRE_GRASP = [0, 0.529, 0, -1.57, 0, 2.28, 0.695]
LOWER = [0, 0.75, 0, -1.57, 0, 2.6, 0.695]
LIFT = [0, 0.0176, 0, -1.57, 0, 2.6, 0.695]
SIDE = [-0.348, 0.0176, 0, -1.57, 0, 2.6, 0.695]
PLACE = [-0.348, 0.723, 0, -1.57, 0, 2.6, 0.695]
RETREAT = [-0.348, 0.0705, 0, -1.57, 0, 2.6, 0.695]


def seconds(stamp):
    return Time.from_msg(stamp).nanoseconds * 1e-9


class ServoNode(Node):
    def __init__(self):
        super().__init__('servo_node')
        p = {name: self.declare_parameter(name, default).value for name, default in {
            'gain_j1': -0.02,  # rad/s per px of horizontal error
            'gain_j2': -0.016,  # rad/s per px of vertical error
            'gain_j6': -0.03,
            # px: close enough to grasp. The detection ROI is 128 px wide at 640x480,
            # so this must stay below 128 (the original demo's 170 was unreachable).
            'grasp_width': 120.0,
            'lost_width': 100.0,  # px: if lost after this, the object is under the hand
            'align_tolerance': 20.0,  # px, horizontal
            'align_tolerance_y': 5.0,  # px, vertical
            'servo_timeout': 4.0,  # s, same as the original 800 steps of 5 ms
            'gripper_open': 0.04,
            'gripper_closed': 0.015,
        }.items()}
        self.p = p
        self.now = None
        self.ctrl = None
        self.error = None  # latest PointStamped
        self.servo_stamp = None
        self.last_width = 0.0
        self.state = None

        self.cmd_pub = self.create_publisher(Float64MultiArray, 'joint_commands', 10)
        self.state_pub = self.create_publisher(String, 'servo/state', 10)
        self.create_subscription(JointState, 'joint_states', self.on_joints, 10)
        self.create_subscription(PointStamped, 'target/error', self.on_error, 10)

    def on_error(self, msg):
        self.error = msg

    def on_joints(self, msg):
        self.now = seconds(msg.header.stamp)
        if self.ctrl is None:
            self.ctrl = np.array(msg.position)
            self.enter('PRE_GRASP')
        self.update()
        self.cmd_pub.publish(Float64MultiArray(data=self.ctrl.tolist()))
        self.state_pub.publish(String(data=self.state))

    def enter(self, state):
        self.get_logger().info(f'[{self.now:.2f}s] {state}')
        self.state = state
        self.t0 = self.now
        self.start = self.ctrl.copy()

    def move(self, arm, gripper, duration, then):
        """Cosine-interpolate from where this state started."""
        a = min(1.0, (self.now - self.t0) / duration)
        target = np.array([*arm, gripper], dtype=float)
        self.ctrl = self.start + 0.5 * (1 - math.cos(math.pi * a)) * (target - self.start)
        if a >= 1.0:
            self.enter(then)

    def update(self):
        opened, closed = self.p['gripper_open'], self.p['gripper_closed']
        if self.state == 'PRE_GRASP':
            self.move(PRE_GRASP, opened, 3.0, 'SCAN')
        elif self.state == 'SCAN':
            # Only trust images taken after the scan started
            if (self.error and self.error.point.z > 0
                    and seconds(self.error.header.stamp) >= self.t0):
                self.last_width = 0.0
                self.servo_stamp = None
                self.enter('SERVO')
            else:
                self.move(LOWER, opened, 5.0, 'FAILED')
        elif self.state == 'SERVO':
            self.servo()
        elif self.state == 'GRASP':
            self.move(self.start[:7], closed, 1.0, 'LIFT')
        elif self.state == 'LIFT':
            self.move(LIFT, closed, 2.0, 'MOVE')
        elif self.state == 'MOVE':
            self.move(SIDE, closed, 3.0, 'PLACE')
        elif self.state == 'PLACE':
            self.move(PLACE, closed, 2.0, 'RELEASE')
        elif self.state == 'RELEASE':
            self.move(PLACE, opened, 1.0, 'RETREAT')
        elif self.state == 'RETREAT':
            self.move(RETREAT, opened, 2.0, 'DONE')
        # DONE and FAILED hold the last command

    def servo(self):
        if self.now - self.t0 > self.p['servo_timeout']:
            # Like the original demo, still try if the object was close
            close = self.last_width > self.p['lost_width']
            self.get_logger().warning(
                f'Servoing timed out at width {self.last_width:.0f} px')
            self.enter('GRASP' if close else 'FAILED')
            return
        stamp = seconds(self.error.header.stamp)
        if self.servo_stamp is None:
            self.servo_stamp = stamp
        dt = stamp - self.servo_stamp
        if dt <= 0:
            return  # no new image yet
        self.servo_stamp = stamp

        e = self.error.point
        if e.z <= 0:
            if self.last_width > self.p['lost_width']:
                self.enter('GRASP')  # too close to see: the object is under the hand
            return
        self.last_width = e.z
        dt = min(dt, 0.1)  # do not jump after a stall
        self.ctrl[0] += self.p['gain_j1'] * e.x * dt
        self.ctrl[1] += self.p['gain_j2'] * e.y * dt
        self.ctrl[5] += self.p['gain_j6'] * e.y * dt
        if (e.z >= self.p['grasp_width'] and abs(e.x) < self.p['align_tolerance']
                and abs(e.y) < self.p['align_tolerance_y']):
            self.enter('GRASP')


def main():
    rclpy.init()
    node = ServoNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
