#!/usr/bin/env python3

import os
import mujoco
import mujoco.viewer
import numpy as np
import time
import math
import cv2
import open3d as o3d

class PandaSmartDemo:
    def __init__(self):
        self.model_path = "/home/ty/mujoco_ros2_ws/mujoco_menagerie/franka_emika_panda/mjx_single_cube.xml"
        if os.path.exists("/home/ty/mujoco_ros2_ws/mujoco_menagerie/franka_emika_panda"):
            os.chdir("/home/ty/mujoco_ros2_ws/mujoco_menagerie/franka_emika_panda")
        
        print(f"Loading Panda model...")
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.use_keyframes()
        self.reset_simulation()
        
        # Optical Flow & Tracking variables
        self.prev_gray = None
        self.tracked_features = None
        self.feature_trajectories = []
        self.motion_history = []
        self.lk_params = dict(winSize=(15, 15),
                             maxLevel=2,
                             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        self.feature_params = dict(maxCorners=100,
                                  qualityLevel=0.01,
                                  minDistance=10,
                                  blockSize=7)
        
        # Camera intrinsics for 3D processing
        self.camera_intrinsics = np.array([
            [525.0, 0.0, 320.0],
            [0.0, 525.0, 240.0], 
            [0.0, 0.0, 1.0]
        ])
    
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

    def set_camera_zoom(self, fovy_degree):
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "hand_cam")
        if cam_id >= 0:
            self.model.cam_fovy[cam_id] = fovy_degree

    def get_vision_data_optical_flow(self, save_path=None):
        """Enhanced vision using optical flow and feature tracking"""
        self.renderer.update_scene(self.data, camera="hand_cam")
        rgb = self.renderer.render()
        
        h, w, _ = rgb.shape
        bgr_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr_full, cv2.COLOR_BGR2GRAY)
        
        # ROI definition
        roi_y_s, roi_y_e = int(h*0.2), int(h*0.85)
        roi_x_s, roi_x_e = int(w*0.4), int(w*0.6)
        roi_gray = gray[roi_y_s:roi_y_e, roi_x_s:roi_x_e]
        
        found = False
        err_x, err_y, width_px = 0, 0, 0
        motion_magnitude = 0
        
        if self.prev_gray is not None:
            # Lucas-Kanade Optical Flow
            if self.tracked_features is not None and len(self.tracked_features) > 0:
                # Track existing features
                new_features, status, error = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, roi_gray, self.tracked_features, None, **self.lk_params)
                
                # Select good points
                good_new = new_features[status == 1]
                good_old = self.tracked_features[status == 1]
                
                if len(good_new) > 5:  # Minimum features for reliable tracking
                    # Calculate motion vectors
                    motion_vectors = good_new - good_old
                    motion_magnitude = np.mean(np.linalg.norm(motion_vectors, axis=1))
                    
                    # Find center of tracked features (object center)
                    feature_center = np.mean(good_new, axis=0)
                    roi_center = np.array([roi_gray.shape[1]/2, roi_gray.shape[0]/2])
                    
                    err_x = feature_center[0] - roi_center[0]
                    err_y = feature_center[1] - roi_center[1]
                    
                    # Estimate object width based on feature spread
                    if len(good_new) > 1:
                        width_px = np.max(good_new[:, 0]) - np.min(good_new[:, 0])
                    
                    found = True
                    
                    # Visualize tracked features and motion vectors
                    for i, (new, old) in enumerate(zip(good_new, good_old)):
                        new_abs = (int(new[0] + roi_x_s), int(new[1] + roi_y_s))
                        old_abs = (int(old[0] + roi_x_s), int(old[1] + roi_y_s))
                        
                        # Draw motion vectors (green arrows)
                        cv2.arrowedLine(bgr_full, old_abs, new_abs, (0, 255, 0), 2)
                        # Draw feature points (red circles)
                        cv2.circle(bgr_full, new_abs, 3, (0, 0, 255), -1)
                    
                    # Draw object center
                    center_abs = (int(feature_center[0] + roi_x_s), int(feature_center[1] + roi_y_s))
                    cv2.circle(bgr_full, center_abs, 8, (255, 0, 0), 3)
                    
                    # Update tracked features
                    self.tracked_features = good_new.reshape(-1, 1, 2)
                else:
                    # Lost tracking, re-detect features
                    self.tracked_features = None
        
        # Detect new features if no tracking or lost tracking
        if self.tracked_features is None or len(self.tracked_features) < 10:
            # Use traditional color detection as fallback for initial detection
            roi_bgr = bgr_full[roi_y_s:roi_y_e, roi_x_s:roi_x_e]
            hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            
            # Red color detection
            lower_red1 = np.array([0, 70, 50])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 70, 50])
            upper_red2 = np.array([180, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            mask = mask1 + mask2
            
            # Find object region
            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                if cv2.contourArea(c) > 30:
                    # Extract features from object region
                    x, y, w_px, h_px = cv2.boundingRect(c)
                    object_roi = roi_gray[y:y+h_px, x:x+w_px]
                    
                    if object_roi.size > 0:
                        # Detect corners/features in object region
                        corners = cv2.goodFeaturesToTrack(object_roi, **self.feature_params)
                        
                        if corners is not None:
                            # Adjust coordinates relative to full ROI
                            corners[:, :, 0] += x
                            corners[:, :, 1] += y
                            self.tracked_features = corners
                            
                            # Calculate initial object info
                            feature_center = np.mean(corners.reshape(-1, 2), axis=0)
                            roi_center = np.array([roi_gray.shape[1]/2, roi_gray.shape[0]/2])
                            
                            err_x = feature_center[0] - roi_center[0]
                            err_y = feature_center[1] - roi_center[1]
                            width_px = w_px
                            found = True
                            
                            # Visualize initial detection
                            for corner in corners:
                                x_abs, y_abs = int(corner[0][0] + roi_x_s), int(corner[0][1] + roi_y_s)
                                cv2.circle(bgr_full, (x_abs, y_abs), 3, (0, 0, 255), -1)
        
        # Store motion data for analysis
        motion_data = {
            'timestamp': time.time(),
            'found': found,
            'err_x': err_x,
            'err_y': err_y,
            'width_px': width_px,
            'motion_magnitude': motion_magnitude,
            'num_features': len(self.tracked_features) if self.tracked_features is not None else 0
        }
        self.motion_history.append(motion_data)
        
        # Keep only recent history
        if len(self.motion_history) > 100:
            self.motion_history = self.motion_history[-100:]
        
        # Update previous frame
        self.prev_gray = roi_gray.copy()
        
        if save_path:
            cv2.imwrite(save_path, bgr_full)
            print(f"[OPTICAL FLOW] Saved to {save_path}")
        
        return found, err_x, err_y, width_px
    
    def get_vision_data_simple(self, save_path=None):
        """Simple color-based detection for visual servoing control"""
        self.renderer.update_scene(self.data, camera="hand_cam")
        rgb = self.renderer.render()
        
        h, w, _ = rgb.shape
        
        # ROI definition
        roi_y_s, roi_y_e = int(h*0.2), int(h*0.85)
        roi_x_s, roi_x_e = int(w*0.4), int(w*0.6)
        
        roi_img = rgb[roi_y_s:roi_y_e, roi_x_s:roi_x_e]
        
        # Red color detection
        bgr_roi = cv2.cvtColor(roi_img, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        
        lower_red1 = np.array([0, 70, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 70, 50])
        upper_red2 = np.array([180, 255, 255])
        
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = mask1 + mask2
        
        # Noise removal
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        found = False
        err_x, err_y, width_px = 0, 0, 0
        
        bgr_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if contours:
            c = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            
            if area > 30:
                x, y, w_px, h_px = cv2.boundingRect(c)
                
                box_cx = x + w_px/2
                box_cy = y + h_px/2
                
                roi_cx = (roi_x_e - roi_x_s)/2
                roi_cy = (roi_y_e - roi_y_s)/2
                
                err_x = box_cx - roi_cx
                err_y = box_cy - roi_cy
                found = True
                width_px = w_px

                # Visualization
                final_x, final_y = x + roi_x_s, y + roi_y_s
                cv2.rectangle(bgr_full, (final_x, final_y), (final_x + w_px, final_y + h_px), (0, 255, 0), 2)
                cv2.circle(bgr_full, (int(final_x + w_px/2), int(final_y + h_px/2)), 4, (0, 0, 255), -1)
        
        if save_path:
            cv2.imwrite(save_path, bgr_full)
            print(f"[SIMPLE VISION] Saved to {save_path}")

        return found, err_x, err_y, width_px

    def get_vision_data(self, save_path=None):
        """Use simple vision for control, optical flow for analysis"""
        # Get simple detection for control
        found, err_x, err_y, width_px = self.get_vision_data_simple(save_path)
        
        # Run optical flow analysis in background (non-blocking)
        if save_path is None:  # Only during servoing, not for snapshots
            self.get_vision_data_optical_flow()  # Updates motion_history
        
        return found, err_x, err_y, width_px

    def analyze_robot_motion(self):
        """Analyze robot arm movement patterns"""
        if len(self.motion_history) < 10:
            return {}
        
        recent_data = self.motion_history[-10:]
        
        # Motion magnitude analysis
        motion_magnitudes = [d['motion_magnitude'] for d in recent_data if d['found']]
        avg_motion = np.mean(motion_magnitudes) if motion_magnitudes else 0
        motion_trend = np.gradient(motion_magnitudes) if len(motion_magnitudes) > 1 else [0]
        
        # Error analysis
        err_x_vals = [d['err_x'] for d in recent_data if d['found']]
        err_y_vals = [d['err_y'] for d in recent_data if d['found']]
        
        tracking_stability = len([d for d in recent_data if d['found']]) / len(recent_data)
        
        # Joint position analysis
        current_joint_pos = self.data.qpos[:7].copy()  # 7 joint positions
        joint_velocities = self.data.qvel[:7].copy()   # 7 joint velocities
        
        analysis = {
            'avg_motion_magnitude': avg_motion,
            'motion_trend': np.mean(motion_trend),
            'tracking_stability': tracking_stability,
            'avg_error_x': np.mean(np.abs(err_x_vals)) if err_x_vals else 0,
            'avg_error_y': np.mean(np.abs(err_y_vals)) if err_y_vals else 0,
            'joint_positions': current_joint_pos.tolist(),
            'joint_velocities': joint_velocities.tolist(),
            'max_joint_velocity': np.max(np.abs(joint_velocities)),
            'timestamp': time.time()
        }
        
        return analysis

    def detect_object_movement_pattern(self):
        """Detect and analyze object movement patterns"""
        if len(self.motion_history) < 20:
            return {}
        
        recent_data = self.motion_history[-20:]
        found_data = [d for d in recent_data if d['found']]
        
        if len(found_data) < 10:
            return {'pattern': 'insufficient_data'}
        
        # Extract position data
        x_positions = [d['err_x'] for d in found_data]
        y_positions = [d['err_y'] for d in found_data]
        timestamps = [d['timestamp'] for d in found_data]
        
        # Calculate velocities
        dt = np.diff(timestamps)
        vx = np.diff(x_positions) / dt
        vy = np.diff(y_positions) / dt
        
        # Movement pattern analysis
        total_displacement = np.sqrt(np.sum(np.diff(x_positions)**2 + np.diff(y_positions)**2))
        net_displacement = np.sqrt((x_positions[-1] - x_positions[0])**2 + 
                                 (y_positions[-1] - y_positions[0])**2)
        
        # Pattern classification
        if total_displacement < 5:
            pattern = 'stationary'
        elif net_displacement / total_displacement > 0.8:
            pattern = 'linear_motion'
        elif len(vx) > 5:
            # Check for oscillatory motion
            x_autocorr = np.correlate(vx - np.mean(vx), vx - np.mean(vx), mode='full')
            if np.max(x_autocorr[len(x_autocorr)//2 + 1:]) > 0.5 * np.max(x_autocorr):
                pattern = 'oscillatory'
            else:
                pattern = 'complex_motion'
        else:
            pattern = 'unknown'
        
        analysis = {
            'pattern': pattern,
            'total_displacement': total_displacement,
            'net_displacement': net_displacement,
            'avg_velocity_x': np.mean(np.abs(vx)) if len(vx) > 0 else 0,
            'avg_velocity_y': np.mean(np.abs(vy)) if len(vy) > 0 else 0,
            'motion_efficiency': net_displacement / total_displacement if total_displacement > 0 else 0,
            'tracking_duration': timestamps[-1] - timestamps[0],
            'num_tracking_points': len(found_data)
        }
        
        return analysis

    def move_to_pose(self, target_ctrl, duration=3.0, viewer=None):
        """Simple movement function from original code"""
        current_ctrl = self.data.ctrl[:len(target_ctrl)].copy()
        steps = int(duration / (self.model.opt.timestep or 0.002))
        
        for i in range(steps):
            alpha = 0.5 * (1 - math.cos(math.pi * i / steps))
            self.data.ctrl[:len(target_ctrl)] = current_ctrl + alpha * (target_ctrl - current_ctrl)
            mujoco.mj_step(self.model, self.data)
            if viewer: viewer.sync()

    def approach_with_vision(self, target_pose, viewer):
        """
        [Task 2 Replacement]
        Move from Task 1 position to Task 2 (Lower) position,
        stop immediately and return True if object is detected during movement.
        """
        print("--- Scanning while lowering... ---")
        self.set_camera_zoom(60)
        
        current_ctrl = self.data.ctrl[:8].copy()
        target_ctrl = target_pose[:8]
        steps = 1000 # descend slowly
        
        for i in range(steps):
            # 1. move a little (interpolation)
            alpha = i / steps
            self.data.ctrl[:8] = current_ctrl * (1-alpha) + target_ctrl * alpha
            mujoco.mj_step(self.model, self.data)
            if i % 5 == 0 and viewer: viewer.sync()
            
            # 2. vision check (every step)
            found, _, _, _ = self.get_vision_data()
            
            if found:
                print(f"[VISION] Object Detected at step {i}/{steps}! Stopping descent.")
                return True # object found! stop moving
            
            time.sleep(0.002)
            
        return False # reached the bottom without finding it

    def create_synthetic_depth(self, shape):
        """Create synthetic depth image based on red cube position"""
        h, w = shape
        depth = np.ones((h, w), dtype=np.float32) * 2.0  # 2m background
        
        # Get red cube position
        box_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        
        if box_id >= 0:
            object_pos = self.data.xpos[box_id]
            object_depth = object_pos[2] + 0.8  # Camera offset
            
            # Create depth region for object
            center_y, center_x = h // 2, w // 2
            size_y, size_x = 50, 40
            
            y1, y2 = max(0, center_y - size_y), min(h, center_y + size_y)
            x1, x2 = max(0, center_x - size_x), min(w, center_x + size_x)
            
            depth[y1:y2, x1:x2] = object_depth
        
        return depth

    def depth_to_pointcloud(self, depth_image):
        """Convert depth image to 3D point cloud"""
        h, w = depth_image.shape
        
        # Create pixel coordinates
        pixel_v, pixel_u = np.mgrid[0:h, 0:w]
        
        # Convert to camera coordinates
        fx, fy = self.camera_intrinsics[0, 0], self.camera_intrinsics[1, 1]
        cx, cy = self.camera_intrinsics[0, 2], self.camera_intrinsics[1, 2]
        
        # 3D coordinates in camera frame
        z = depth_image
        x = (pixel_u - cx) * z / fx
        y = (pixel_v - cy) * z / fy
        
        # Stack to create point cloud
        points = np.stack([x, y, z], axis=-1)
        valid_mask = (z > 0.1) & (z < 3.0)  # Filter valid depth range
        pointcloud = points[valid_mask]
        
        return pointcloud

    def compute_enhanced_grasps(self, pointcloud):
        """Compute grasp poses using simple heuristics"""
        if len(pointcloud) < 10:
            return []
            
        # Simple grasp pose generation around object center
        center = np.mean(pointcloud, axis=0)
        
        # Generate multiple grasp candidates
        grasp_poses = []
        for i, angle in enumerate([0, 45, 90, 135, 180]):
            angle_rad = np.radians(angle)
            
            # Approach vector (from top)
            approach = np.array([0, 0, -1])
            
            # Closing direction (gripper fingers)
            closing = np.array([np.cos(angle_rad), np.sin(angle_rad), 0])
            
            # Binormal (perpendicular to both)
            binormal = np.cross(approach, closing)
            
            # Position slightly above object center
            position = center + np.array([0, 0, 0.05])
            
            grasp_poses.append({
                'position': position,
                'approach': approach,
                'closing': closing,
                'binormal': binormal,
                'quality': 0.8 - i * 0.1,  # Decreasing quality
                'width': 0.04  # 4cm gripper opening
            })
        
        return grasp_poses

    def show_grasp_visualization(self, pointcloud, grasp_poses):
        """Show GraspNet grasp visualization in separate window"""
        
        # Create Open3D point cloud for 3D visualization
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointcloud)
        pcd.paint_uniform_color([0.7, 0.3, 0.3])  # Red-ish color for cube
        
        # Create gripper geometries for each grasp pose
        gripper_geometries = []
        
        for i, grasp in enumerate(grasp_poses):
            if i >= 3:  # Show only top 3 grasps
                break
                
            pos = grasp['position']
            approach = grasp['approach']
            closing = grasp['closing']
            width = grasp['width']
            
            # Create simple gripper representation (two parallel planes)
            finger_length = 0.03
            finger_width = 0.005
            
            # Left finger
            left_finger = o3d.geometry.TriangleMesh.create_box(
                finger_width, width/2, finger_length)
            left_finger.translate(pos - closing * width/4)
            left_finger.paint_uniform_color([0.2, 0.8, 0.2])  # Green
            
            # Right finger  
            right_finger = o3d.geometry.TriangleMesh.create_box(
                finger_width, width/2, finger_length)
            right_finger.translate(pos + closing * width/4)
            right_finger.paint_uniform_color([0.2, 0.8, 0.2])  # Green
            
            gripper_geometries.extend([left_finger, right_finger])
            
            # Add approach arrow
            arrow_length = 0.04
            arrow = o3d.geometry.TriangleMesh.create_cylinder(
                radius=0.002, height=arrow_length)
            arrow.translate([0, 0, arrow_length/2])
            arrow.translate(pos)
            arrow.paint_uniform_color([1.0, 1.0, 0.0])  # Yellow arrow
            gripper_geometries.append(arrow)
        
        # Create coordinate frame at object center
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
        coord_frame.translate(np.mean(pointcloud, axis=0))
        
        # Show 3D visualization quickly without blocking
        print("🎯 Creating GraspNet visualization...")
        
        geometries = [pcd, coord_frame] + gripper_geometries
        
        try:
            # Interactive visualization window that stays open
            vis = o3d.visualization.Visualizer()
            vis.create_window("GraspNet Visualization", width=800, height=600, visible=True)
            
            for geom in geometries:
                vis.add_geometry(geom)
            
            # Set camera view for better visualization
            vis.poll_events()
            vis.update_renderer()
            
            # Save screenshot first
            vis.capture_screen_image("/home/ty/mujoco_ros2_ws/graspnet_visualization.png")
            print("💾 GraspNet visualization saved: graspnet_visualization.png")
            print("🔍 GraspNet window opened. Close the window when you're done viewing...")
            
            # Keep window open for user interaction
            vis.run()  # This will keep the window open until user closes it
            vis.destroy_window()
            
        except:
            # Fallback: print grasp info instead
            print(f"🎯 Generated {len(grasp_poses)} grasp poses:")
            for i, grasp in enumerate(grasp_poses[:3]):
                pos = grasp['position']
                quality = grasp['quality']
                print(f"   Grasp {i+1}: pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), quality={quality:.2f}")

    def snapshot_phase(self):
        print("--- Taking Snapshots (Zoom Out -> In) + GraspNet Analysis ---")
        time.sleep(0.5)
        self.set_camera_zoom(100)
        self.get_vision_data(save_path="/home/ty/mujoco_ros2_ws/1_zoom_out.jpg")
        time.sleep(0.5)
        self.set_camera_zoom(60)
        self.get_vision_data(save_path="/home/ty/mujoco_ros2_ws/2_zoom_in.jpg")
        
        # 🎯 GraspNet Analysis
        try:
            # Get current RGB image
            self.renderer.update_scene(self.data, camera="hand_cam")
            rgb_image = self.renderer.render()
            
            # Create synthetic depth
            depth_image = self.create_synthetic_depth(rgb_image.shape[:2])
            
            # Convert to point cloud
            pointcloud = self.depth_to_pointcloud(depth_image)
            
            if len(pointcloud) > 50:  # Minimum points for grasp computation
                # Compute grasp poses
                grasp_poses = self.compute_enhanced_grasps(pointcloud)
                
                if grasp_poses:
                    print(f"🎯 Found {len(grasp_poses)} grasp candidates!")
                    # Show 3D grasp visualization
                    self.show_grasp_visualization(pointcloud, grasp_poses)
                else:
                    print("⚠️ No grasp candidates found")
            else:
                print("⚠️ Not enough point cloud data for grasp analysis")
        except Exception as e:
            print(f"⚠️ GraspNet analysis failed: {e}")
        
        time.sleep(0.5)

    def visual_servoing(self, viewer):
        print("--- Visual Servoing Started ---")
        self.set_camera_zoom(60)
        
        max_steps = 800  # shorter
        step = 0
        
        # gains
        GAIN_J1 = -0.0001 
        GAIN_J2 = -0.00008 
        GAIN_J6 = -0.00015

        # [Key] Variable to remember the last known width
        last_known_width = 0

        while step < max_steps:
            step += 1
            
            found, err_x, err_y, width = self.get_vision_data()
            
            if found:
                # while the object is visible, keep updating the width (memory)
                last_known_width = width
                
                # [Normal approach control]
                current_ctrl = self.data.ctrl.copy()
                current_ctrl[0] += err_x * GAIN_J1
                current_ctrl[1] += err_y * GAIN_J2
                current_ctrl[5] += err_y * GAIN_J6
                self.data.ctrl[:] = current_ctrl
                
                # grasp if very close (170 px or more) and well aligned
                if width > 170 and abs(err_x) < 20:
                    print(f"Target Aligned (Visible)! Width: {width}px -> Grasping.")
                    return width

            else:
                # [User request implementation]
                # Object not visible (Width = 0), but was close until recently (>100).
                # -> This means "directly below", so execute grasping immediately!
                if last_known_width > 100:
                    print(f"Target Lost (Too Close) -> Width: 0. GRASPING NOW!")
                    return last_known_width
                
                # If not found for real, wait
                mujoco.mj_step(self.model, self.data)
                if viewer: viewer.sync()
                continue

            mujoco.mj_step(self.model, self.data)
            if viewer: viewer.sync()
            time.sleep(0.005)
            
            if step % 50 == 0:
                # Analyze motion patterns
                robot_analysis = self.analyze_robot_motion()
                object_analysis = self.detect_object_movement_pattern()
                
                print(f"[Servo] Width:{width} (Last:{last_known_width}) | ErrY:{err_y:.1f}")
                # if robot_analysis:
                #     print(f"[Motion] Stability:{robot_analysis.get('tracking_stability', 0):.2f} | "
                #           f"Motion:{robot_analysis.get('avg_motion_magnitude', 0):.2f}")
                # if object_analysis.get('pattern'):
                #     print(f"[Object] Pattern:{object_analysis['pattern']} | "
                #           f"Efficiency:{object_analysis.get('motion_efficiency', 0):.2f}")
                
                if err_y == 0.0: return last_known_width

        return last_known_width

    def run_demo(self, viewer):
        # Define original poses
        OPEN = 0.04
        # Task 1: Pre-grasp (hover pose)
        pose_task1 = np.array([0, 0.529, 0, -1.57, 0, 2.28, 0.695, OPEN])
        # Task 2: Lower (descending pose - target)
        pose_task2 = np.array([0, 0.75, 0, -1.57, 0, 2.6, 0.695, OPEN])

        poses = [
            np.array([0, 0.529, 0, -1.57, 0, 2.28, 0.695, 0.04]),      # Task 1: Pre-grasp
            np.array([0, 0.75, 0, -1.57, 0, 2.6, 0.695, 0.04]),      # Task 2: Lower to Grasp Position
            np.array([0, 0.77, 0, -1.57, 0, 2.6, 0.695, 0]),         # Task 3: Grasp
            np.array([0, 0.0176, 0, -1.57, 0, 2.6, 0.695, 0]),        # Task 4: Lift
            np.array([-0.348, 0.0176, 0, -1.57, 0, 2.6, 0.695, 0]),   # Task 5: Move to side
            np.array([-0.348, 0.723, 0, -1.57, 0, 2.6, 0.695, 0.04]),# Task 6: Place (Gripper Open)
            np.array([-0.348, 0.0705, 0, -1.57, 0, 2.6, 0.695, 0.04])# Task 7: Return to Idle
        ]
        # --- 1. Task 1: Move to Pre-Grasp position (no vision) ---
        print("\nStep 1: Moving to Pre-Grasp Pose (Blind Move)...")
        self.move_to_pose(pose_task1, duration=3.0, viewer=viewer)
        time.sleep(0.5)

        # --- 2. Task 2: Lower while searching for object (Approach & Search) ---
        print("\nStep 2: Lowering & Scanning...")
        found = self.approach_with_vision(pose_task2, viewer)
        
        if not found:
            print("Object not found during descent. Check position.")
            return

        # --- 3. Object found! Take snapshots ---
        self.snapshot_phase()

        # --- 4. Task 3 replacement: Visual Servoing (precise approach) ---
        print("\nStep 3: Servoing to Object...")
        final_width = self.visual_servoing(viewer)
        print(final_width)
        # --- 5. Grasp ---
        print("\nStep 4: Grasping...")
        current_pose = self.data.ctrl.copy()
        current_pose[7] = 0.015 # Close grip
        self.data.ctrl[:] = current_pose
        for _ in range(200):
            mujoco.mj_step(self.model, self.data)
            viewer.sync()

        # --- 6. Lift ---
        print("\nStep 5: Lifting...")
        lift_pose = poses[3]  # Task 4: Lift pose
        self.move_to_pose(lift_pose, duration=2.0, viewer=viewer)
        time.sleep(0.5)
        
        # --- 7. Move to side ---
        print("\nStep 6: Moving to side...")
        side_pose = poses[4]  # Task 5: Move to side
        self.move_to_pose(side_pose, duration=3.0, viewer=viewer)
        time.sleep(0.5)
        
        # --- 8. Place ---
        print("\nStep 7: Placing object...")
        place_pose = poses[5]  # Task 6: Place
        self.move_to_pose(place_pose, duration=2.0, viewer=viewer)
        time.sleep(0.5)
        
        # --- 9. Return ---
        print("\nStep 8: Returning to idle...")
        return_pose = poses[6]  # Task 7: Return to idle
        self.move_to_pose(return_pose, duration=2.0, viewer=viewer)
def main():
    demo = PandaSmartDemo()
    print("Panda: Task 1 Move -> Task 2 Scan -> Snapshot -> Servo")
    with mujoco.viewer.launch_passive(demo.model, demo.data) as viewer:
        demo.run_demo(viewer)
        print("\n✅ Demo completed! Waiting 10 seconds before exit...")
        print("🔍 Camera window will stay open. Press any key to exit...")
        
        # Keep window open longer
        time.sleep(10)
        
        # Wait for user input to close
        try:
            input("Press Enter to close the window...")
        except:
            pass
        
        print("🛑 Exiting demo...")

if __name__ == "__main__":
    main()