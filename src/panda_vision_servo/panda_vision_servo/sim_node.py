"""MuJoCo Panda: publishes camera, joint and object state, accepts joint targets."""
import os
from array import array

import mujoco
import mujoco.viewer
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray


class SimNode(Node):
    def __init__(self):
        super().__init__('sim_node')
        workspace = os.path.expanduser(self.declare_parameter('workspace', os.getcwd()).value)
        headless = self.declare_parameter('headless', False).value
        camera_hz = self.declare_parameter('camera_hz', 30.0).value
        fovy = self.declare_parameter('camera_fovy', 60.0).value

        # The scene XML has an absolute mesh path from the original machine.
        # Point it at this workspace instead of editing the file.
        spec = mujoco.MjSpec.from_file(os.path.join(
            workspace, 'mujoco_menagerie/franka_emika_panda/mjx_single_cube.xml'))
        for mesh in spec.meshes:
            if mesh.name == 'aligned_object':
                mesh.file = os.path.join(workspace, 'object_h150mm_rot_x.stl')
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key('home').id)
        mujoco.mj_forward(self.model, self.data)
        self.model.cam_fovy[self.model.camera('hand_cam').id] = fovy
        self.joints = [f'joint{i}' for i in range(1, 8)] + ['finger_joint1']

        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.viewer = None if headless else mujoco.viewer.launch_passive(self.model, self.data)

        self.image_pub = self.create_publisher(
            Image, 'camera/image_raw', qos_profile_sensor_data)
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        # Ground truth, for checking results only. The controller does not use it.
        self.object_pub = self.create_publisher(PoseStamped, 'sim/object_pose', 10)
        self.create_subscription(Float64MultiArray, 'joint_commands', self.on_command, 10)

        self.steps = max(1, round(0.01 / self.model.opt.timestep))
        self.create_timer(self.steps * self.model.opt.timestep, self.step)
        self.create_timer(1.0 / camera_hz, self.publish_image)

    def stamp(self):
        return Time(nanoseconds=int(self.data.time * 1e9)).to_msg()

    def on_command(self, msg):
        if len(msg.data) != self.model.nu:
            self.get_logger().error(f'Expected {self.model.nu} values, got {len(msg.data)}')
            return
        self.data.ctrl[:] = msg.data  # MuJoCo clamps to each actuator's ctrlrange

    def step(self):
        mujoco.mj_step(self.model, self.data, self.steps)
        if self.viewer:
            self.viewer.sync()

        joints = JointState(name=self.joints)
        joints.header.stamp = self.stamp()
        joints.position = [float(self.data.joint(j).qpos[0]) for j in self.joints]
        joints.velocity = [float(self.data.joint(j).qvel[0]) for j in self.joints]
        self.joint_pub.publish(joints)

        pose = PoseStamped()
        pose.header.stamp = joints.header.stamp
        pose.header.frame_id = 'world'
        body = self.data.body('box')
        p, o = pose.pose.position, pose.pose.orientation
        p.x, p.y, p.z = map(float, body.xpos)
        o.w, o.x, o.y, o.z = map(float, body.xquat)
        self.object_pub.publish(pose)

    def publish_image(self):
        self.renderer.update_scene(self.data, camera='hand_cam')
        rgb = self.renderer.render()
        msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding='rgb8',
                    step=rgb.shape[1] * 3, data=array('B', rgb.tobytes()))
        msg.header.stamp = self.stamp()
        msg.header.frame_id = 'hand_cam'
        self.image_pub.publish(msg)

    def close(self):
        if self.viewer:
            self.viewer.close()
        self.renderer.close()


def main():
    rclpy.init()
    node = SimNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
