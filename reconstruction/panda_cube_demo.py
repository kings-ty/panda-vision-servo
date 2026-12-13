#!/usr/bin/env python3

import os
import mujoco
import mujoco.viewer
import numpy as np
import time
import math

class PandaCubeDemo:
    def __init__(self, model_path=None, object_mesh_path=None):
        # Auto-detect or use provided model path
        if model_path is None:
            # Try common locations
            possible_paths = [
                "mujoco_menagerie/franka_emika_panda/mjx_single_cube.xml",
                "/home/ty/mujoco_ros2_ws/mujoco_menagerie/franka_emika_panda/mjx_single_cube.xml",
                "mjx_single_cube.xml"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path is None:
                raise FileNotFoundError(
                    "Could not find mjx_single_cube.xml. Please specify model_path parameter.\n"
                    "Or ensure MuJoCo Menagerie is installed."
                )
        
        self.model_path = os.path.abspath(model_path)
        self.model_dir = os.path.dirname(self.model_path)
        
        # Change to model directory for relative mesh loading
        original_dir = os.getcwd()
        os.chdir(self.model_dir)
        
        # Update object mesh if provided
        if object_mesh_path and os.path.exists(object_mesh_path):
            self._update_object_mesh(object_mesh_path)
        
        # Load model and create data
        print(f"Loading Panda cube model...")
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        
        print(f"Model loaded! DOF: {self.model.nq}, Joints: {self.model.njnt}, Bodies: {self.model.nbody}")
        
        # Find joint IDs
        self.joint_names = [
            'joint1', 'joint2', 'joint3', 'joint4', 
            'joint5', 'joint6', 'joint7'
        ]
        
        self.gripper_joints = ['finger_joint1', 'finger_joint2']
        
        # Get joint IDs
        self.joint_ids = []
        for name in self.joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id >= 0:
                self.joint_ids.append(joint_id)
                print(f"Found joint: {name} (ID: {joint_id})")
        
        # Get gripper joint IDs
        self.gripper_ids = []
        for name in self.gripper_joints:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id >= 0:
                self.gripper_ids.append(joint_id)
                print(f"Found gripper joint: {name} (ID: {joint_id})")
        
        # Print all bodies
        print("Available bodies:")
        for i in range(self.model.nbody):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            print(f"  {i}: {body_name}")
        
        # Use predefined keyframes
        self.use_keyframes()
        
        self.reset_simulation()
    
    def use_keyframes(self):
        """Set up keyframes from the model"""
        self.keyframes = {}
        for i in range(self.model.nkey):
            key_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_KEY, i)
            if key_name:
                self.keyframes[key_name] = i
                print(f"Found keyframe: {key_name} (ID: {i})")
    
    def reset_simulation(self):
        """Reset simulation to initial state"""
        mujoco.mj_resetData(self.model, self.data)
        
        # Use home keyframe if available
        if 'home' in self.keyframes:
            key_id = self.keyframes['home']
            # Copy keyframe qpos and ctrl to data
            self.data.qpos[:] = self.model.key_qpos[key_id]
            self.data.ctrl[:] = self.model.key_ctrl[key_id]
            print("Set to 'home' keyframe")
        
        mujoco.mj_forward(self.model, self.data)
    
    def get_object_pos(self, object_name):
        """Get object position"""
        obj_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, object_name)
        if obj_body_id >= 0:
            return self.data.xpos[obj_body_id].copy()
        return None
    
    def get_end_effector_pos(self):
        """Get end-effector position"""
        ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
        if ee_body_id >= 0:
            return self.data.xpos[ee_body_id].copy()
        return None
    
    def move_to_pose(self, target_ctrl, duration=3.0, viewer=None):
        """Move robot to a target pose by interpolating all 8 position-controlled actuators (including gripper)."""
        
        current_ctrl = self.data.ctrl[:len(target_ctrl)].copy()

        steps = int(duration / (self.model.opt.timestep or 0.002))
        
        for i in range(steps):
            alpha = 0.5 * (1 - math.cos(math.pi * i / steps))
            interpolated_ctrl = current_ctrl + alpha * (target_ctrl - current_ctrl)
            self.data.ctrl[:len(target_ctrl)] = interpolated_ctrl
            
            mujoco.mj_step(self.model, self.data)
            
            if viewer and viewer.is_running():
                viewer.sync()
            
        self.data.ctrl[:len(target_ctrl)] = target_ctrl
        
        print(f"-> Moved to target pose: {np.round(target_ctrl, 3)}")
        return True
    
    def run_task_sequence(self, viewer):
        """Runs the new 7-step sequence based on the user's task1-7 images."""
        print("--- Running New 7-Step Task Sequence (from task1-7.png) ---")

        # Define the sequence of poses from the image analysis
        # Each pose is a numpy array of all 8 actuator values.
        poses = [
            np.array([0, 0.529, 0, -1.57, 0, 2.28, 0.695, 0.04]),      # Task 1: Pre-grasp
            np.array([0, 0.75, 0, -1.57, 0, 2.6, 0.695, 0.04]),      # Task 2: Lower to Grasp Position
            np.array([0, 0.77, 0, -1.57, 0, 2.6, 0.695, 0]),         # Task 3: Grasp
            np.array([0, 0.0176, 0, -1.57, 0, 2.6, 0.695, 0]),        # Task 4: Lift
            np.array([-0.348, 0.0176, 0, -1.57, 0, 2.6, 0.695, 0]),   # Task 5: Move to side
            np.array([-0.348, 0.723, 0, -1.57, 0, 2.6, 0.695, 0.04]),# Task 6: Place (Gripper Open)
            np.array([-0.348, 0.0705, 0, -1.57, 0, 2.6, 0.695, 0.04])# Task 7: Return to Idle
        ]

        # --- Execute the sequence ---
        print("\nStep 1: Moving to Pre-Grasp Pose...")
        self.move_to_pose(poses[0], duration=3.0, viewer=viewer)

        print("\nStep 2: Lowering to Grasp Position...")
        self.move_to_pose(poses[1], duration=2.0, viewer=viewer)

        print("\nStep 3: Grasping...")
        self.move_to_pose(poses[2], duration=1.5, viewer=viewer)
        time.sleep(0.5) # Pause to ensure grip

        print("\nStep 4: Lifting object...")
        self.move_to_pose(poses[3], duration=2.0, viewer=viewer)
        time.sleep(1.0) # Pause after lift

        print("\nStep 5: Moving to side...")
        self.move_to_pose(poses[4], duration=3.0, viewer=viewer)

        print("\nStep 6: Placing object...")
        self.move_to_pose(poses[5], duration=2.0, viewer=viewer)
        time.sleep(0.5) # Pause to ensure release

        print("\nStep 7: Returning to Idle Pose...")
        self.move_to_pose(poses[6], duration=3.0, viewer=viewer)

        print("\n--- New 7-Step Task Sequence Complete! ---")

    def _update_object_mesh(self, mesh_path):
        """Update the XML file to use a custom object mesh"""
        import xml.etree.ElementTree as ET
        
        # Read the XML file
        tree = ET.parse(self.model_path)
        root = tree.getroot()
        
        # Find the mesh asset
        for asset in root.findall('.//asset/mesh[@name="aligned_object"]'):
            asset.set('file', os.path.abspath(mesh_path))
            break
        
        # Save updated XML
        updated_path = os.path.join(self.model_dir, "mjx_single_cube_updated.xml")
        tree.write(updated_path)
        self.model_path = updated_path
        print(f"Updated object mesh to: {mesh_path}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Panda Cube Pick and Place Demo')
    parser.add_argument('--model', help='Path to MuJoCo XML model file')
    parser.add_argument('--object', help='Path to object mesh file (STL/OBJ)')
    parser.add_argument('--interactive-only', action='store_true', 
                       help='Skip automated sequence, only run interactive mode')
    parser.add_argument('--interactive', action='store_true',
                       help='Enable interactive mode after automated sequence')
    
    args = parser.parse_args()
    
    try:
        # Initialize with custom paths if provided
        panda = PandaCubeDemo(model_path=args.model, object_mesh_path=args.object)
        
        if not args.interactive_only:
            # --- 1. Run the automated demo in a passive viewer ---
            print("Panda Cube Pick and Place Demo")
            print("Running automated demo...")
            
            with mujoco.viewer.launch_passive(panda.model, panda.data) as viewer:
                # Run the user-defined pick-and-place sequence
                panda.run_task_sequence(viewer)
                
                # Keep viewer open for a few seconds to show the final state
                print("Sequence finished! Pausing for 3 seconds...")
                time.sleep(3)
        
        # --- 2. Launch the interactive viewer with sliders ---
        if args.interactive or args.interactive_only:
            print("\nStarting interactive session.")
            print("Use the sliders in the 'Control' panel of the new window to move the robot.")
            print("Close the window to exit the program.")

            # Reset the simulation to the home position for interactive control
            panda.reset_simulation()
            
            # Launch the standard viewer which has joint control sliders
            mujoco.viewer.launch(panda.model, panda.data)
        else:
            print("\nDemo completed!")
            print("To enable interactive mode, add --interactive flag")
                
    except Exception as e:
        print(f"Error: {e}")
        print("\nUsage examples:")
        print("  python3 panda_cube_demo.py")
        print("  python3 panda_cube_demo.py --object path/to/your/object.obj")
        print("  python3 panda_cube_demo.py --interactive  # Enable interactive mode")
        print("  python3 panda_cube_demo.py --interactive-only  # Skip demo, interactive only")
        print("  python3 panda_cube_demo.py --model path/to/model.xml --object path/to/object.stl")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()