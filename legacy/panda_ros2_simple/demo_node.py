#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import numpy as np
import time
from std_msgs.msg import Float64MultiArray, Bool

class DemoNode(Node):
    def __init__(self):
        super().__init__('demo_node')
        
        # Publishers
        self.joint_commands_publisher = self.create_publisher(
            Float64MultiArray, 'robot/joint_commands', 10)
        
        # Original poses from panda_cube_demo.py
        OPEN = 0.04
        self.poses = [
            np.array([0, 0.529, 0, -1.57, 0, 2.28, 0.695, OPEN]),      # Pre-grasp
            np.array([0, 0.75, 0, -1.57, 0, 2.6, 0.695, OPEN]),       # Approach
            np.array([0, 0.77, 0, -1.57, 0, 2.6, 0.695, 0.015]),      # Grasp
            np.array([0, 0.0176, 0, -1.57, 0, 2.6, 0.695, 0.015]),    # Lift
            np.array([-0.348, 0.0176, 0, -1.57, 0, 2.6, 0.695, 0.015]), # Move side
            np.array([-0.348, 0.723, 0, -1.57, 0, 2.6, 0.695, OPEN]), # Place
            np.array([-0.348, 0.0705, 0, -1.57, 0, 2.6, 0.695, OPEN]) # Return
        ]
        
        self.current_pose = 0
        self.timer = self.create_timer(5.0, self.next_pose)  # next pose every 5 s
        
        print("🎭 Demo controller ready!")
        print("🚀 Starting demo sequence...")

    def next_pose(self):
        if self.current_pose < len(self.poses):
            pose_names = ["Pre-grasp", "Approach", "Grasp", "Lift", "Move side", "Place", "Return"]
            print(f"🎯 Step {self.current_pose + 1}: {pose_names[self.current_pose]}")
            
            cmd_msg = Float64MultiArray()
            cmd_msg.data = list(self.poses[self.current_pose])
            self.joint_commands_publisher.publish(cmd_msg)
            
            self.current_pose += 1
        else:
            print("✅ Demo sequence completed!")
            self.current_pose = 0  # Restart

def main():
    rclpy.init()
    node = DemoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()

if __name__ == '__main__':
    main()