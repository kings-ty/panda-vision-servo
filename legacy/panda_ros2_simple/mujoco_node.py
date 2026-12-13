#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import mujoco
import mujoco.viewer
import numpy as np
import os
from std_msgs.msg import Float64MultiArray, Bool
import cv2
import time

class MujocoNode(Node):
    def __init__(self):
        super().__init__('mujoco_node')
        
        self.model_path = "/home/ty/mujoco_ros2_ws/mujoco_menagerie/franka_emika_panda/mjx_single_cube.xml"
        if os.path.exists("/home/ty/mujoco_ros2_ws/mujoco_menagerie/franka_emika_panda"):
            os.chdir("/home/ty/mujoco_ros2_ws/mujoco_menagerie/franka_emika_panda")
        
        print("🤖 Loading MuJoCo Panda model...")
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        
        self.setup_keyframes()
        self.reset_simulation()
        
        # Publishers
        self.rgb_publisher = self.create_publisher(Float64MultiArray, 'camera/rgb_data', 10)
        self.robot_state_publisher = self.create_publisher(Float64MultiArray, 'robot/joint_states', 10)
        
        # Subscribers  
        self.control_subscriber = self.create_subscription(
            Float64MultiArray, 'robot/joint_commands', self.control_callback, 10)
        
        # Timer for simulation
        self.timer = self.create_timer(0.01, self.simulation_step)
        
        # Start viewer
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        print("✅ MuJoCo node ready with viewer!")

    def setup_keyframes(self):
        self.keyframes = {}
        for i in range(self.model.nkey):
            key_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_KEY, i)
            if key_name:
                self.keyframes[key_name] = i

    def reset_simulation(self):
        mujoco.mj_resetData(self.model, self.data)
        if 'home' in self.keyframes:
            key_id = self.keyframes['home']
            self.data.qpos[:] = self.model.key_qpos[key_id]
            self.data.ctrl[:] = self.model.key_ctrl[key_id]
        mujoco.mj_forward(self.model, self.data)

    def control_callback(self, msg):
        if len(msg.data) >= 8:
            self.data.ctrl[:] = msg.data[:8]

    def simulation_step(self):
        mujoco.mj_step(self.model, self.data)
        if self.viewer:
            self.viewer.sync()
        
        # Publish robot state
        state_msg = Float64MultiArray()
        state_msg.data = list(self.data.qpos[:8])
        self.robot_state_publisher.publish(state_msg)

def main():
    rclpy.init()
    node = MujocoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()

if __name__ == '__main__':
    main()