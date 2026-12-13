"""
Specialized plot generators for different aspects of SfM reconstruction.
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Tuple, Optional
import cv2

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class PlotGenerator:
    """Generate specialized plots for SfM analysis."""
    
    @staticmethod
    def create_feature_matches_plot(img1: np.ndarray, img2: np.ndarray,
                                  kp1: List, kp2: List, 
                                  matches: List[cv2.DMatch],
                                  max_matches: int = 50) -> np.ndarray:
        """
        Create feature matching visualization.
        
        Args:
            img1, img2: Input images
            kp1, kp2: Keypoints
            matches: Feature matches
            max_matches: Maximum number of matches to display
            
        Returns:
            Combined image with matches drawn
        """
        # Limit number of matches for clarity
        display_matches = matches[:max_matches] if len(matches) > max_matches else matches
        
        # Create match visualization
        match_img = cv2.drawMatches(img1, kp1, img2, kp2, display_matches, None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        
        return match_img
    
    @staticmethod
    def create_epipolar_lines_plot(img1: np.ndarray, img2: np.ndarray,
                                 pts1: np.ndarray, pts2: np.ndarray,
                                 F: np.ndarray, num_lines: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Draw epipolar lines for stereo pair.
        
        Args:
            img1, img2: Input images
            pts1, pts2: Corresponding points
            F: Fundamental matrix
            num_lines: Number of epipolar lines to draw
            
        Returns:
            Images with epipolar lines drawn
        """
        def draw_lines(img, lines, pts):
            """Draw epipolar lines on image."""
            r, c = img.shape[:2]
            img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img.copy()
            
            for r_line, pt in zip(lines, pts):
                color = tuple(np.random.randint(0, 255, 3).tolist())
                x0, y0 = map(int, [0, -r_line[2]/r_line[1]])
                x1, y1 = map(int, [c, -(r_line[2]+r_line[0]*c)/r_line[1]])
                img_color = cv2.line(img_color, (x0, y0), (x1, y1), color, 1)
                img_color = cv2.circle(img_color, tuple(map(int, pt)), 5, color, -1)
            
            return img_color
        
        # Select subset of points
        indices = np.random.choice(len(pts1), min(num_lines, len(pts1)), replace=False)
        selected_pts1 = pts1[indices].reshape(-1, 1, 2)
        selected_pts2 = pts2[indices].reshape(-1, 1, 2)
        
        # Compute epipolar lines
        lines1 = cv2.computeCorrespondEpilines(selected_pts2, 2, F).reshape(-1, 3)
        lines2 = cv2.computeCorrespondEpilines(selected_pts1, 1, F).reshape(-1, 3)
        
        # Draw lines
        img1_lines = draw_lines(img1, lines1, selected_pts1.reshape(-1, 2))
        img2_lines = draw_lines(img2, lines2, selected_pts2.reshape(-1, 2))
        
        return img1_lines, img2_lines
    
    @staticmethod
    def create_triangulation_quality_plot(points_3d: np.ndarray, 
                                        triangulation_angles: np.ndarray,
                                        reprojection_errors: np.ndarray) -> plt.Figure:
        """
        Create plots showing triangulation quality metrics.
        
        Args:
            points_3d: 3D points
            triangulation_angles: Triangulation angles in degrees
            reprojection_errors: Reprojection errors in pixels
            
        Returns:
            matplotlib Figure object
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Triangulation angles histogram
        axes[0, 0].hist(triangulation_angles, bins=30, alpha=0.7, edgecolor='black')
        axes[0, 0].axvline(np.mean(triangulation_angles), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(triangulation_angles):.1f}°')
        axes[0, 0].set_xlabel('Triangulation Angle (degrees)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('Triangulation Angle Distribution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Reprojection errors histogram
        axes[0, 1].hist(reprojection_errors, bins=30, alpha=0.7, edgecolor='black')
        axes[0, 1].axvline(np.mean(reprojection_errors), color='red', linestyle='--',
                          label=f'Mean: {np.mean(reprojection_errors):.2f} px')
        axes[0, 1].set_xlabel('Reprojection Error (pixels)')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Reprojection Error Distribution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Angle vs Error scatter plot
        axes[1, 0].scatter(triangulation_angles, reprojection_errors, alpha=0.6)
        axes[1, 0].set_xlabel('Triangulation Angle (degrees)')
        axes[1, 0].set_ylabel('Reprojection Error (pixels)')
        axes[1, 0].set_title('Triangulation Quality Correlation')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 3D points colored by triangulation angle
        if len(points_3d) > 0:
            scatter = axes[1, 1].scatter(points_3d[:, 0], points_3d[:, 1], 
                                       c=triangulation_angles, s=2, alpha=0.6, 
                                       cmap='viridis')
            axes[1, 1].set_xlabel('X (m)')
            axes[1, 1].set_ylabel('Y (m)')
            axes[1, 1].set_title('Points Colored by Triangulation Angle')
            axes[1, 1].axis('equal')
            plt.colorbar(scatter, ax=axes[1, 1], label='Angle (degrees)')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def create_bundle_adjustment_progress_plot(initial_errors: List[float],
                                             final_errors: List[float],
                                             iteration_errors: List[List[float]] = None) -> plt.Figure:
        """
        Create plots showing bundle adjustment optimization progress.
        
        Args:
            initial_errors: Initial reprojection errors
            final_errors: Final reprojection errors after optimization
            iteration_errors: Optional errors at each iteration
            
        Returns:
            matplotlib Figure object
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Before/after error comparison
        axes[0].hist([initial_errors, final_errors], bins=30, alpha=0.7, 
                    label=['Before BA', 'After BA'], color=['red', 'green'])
        axes[0].set_xlabel('Reprojection Error (pixels)')
        axes[0].set_ylabel('Count')
        axes[0].set_title('Bundle Adjustment Error Reduction')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Error reduction scatter plot
        axes[1].scatter(initial_errors, final_errors, alpha=0.6)
        max_error = max(max(initial_errors), max(final_errors))
        axes[1].plot([0, max_error], [0, max_error], 'r--', label='No improvement')
        axes[1].set_xlabel('Initial Error (pixels)')
        axes[1].set_ylabel('Final Error (pixels)')
        axes[1].set_title('Error Reduction per Point')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Optimization progress (if available)
        if iteration_errors:
            mean_errors = [np.mean(errors) for errors in iteration_errors]
            axes[2].plot(mean_errors, 'b-', marker='o')
            axes[2].set_xlabel('Iteration')
            axes[2].set_ylabel('Mean Reprojection Error (pixels)')
            axes[2].set_title('Optimization Progress')
            axes[2].grid(True, alpha=0.3)
        else:
            axes[2].bar(['Initial', 'Final'], [np.mean(initial_errors), np.mean(final_errors)],
                       color=['red', 'green'], alpha=0.7)
            axes[2].set_ylabel('Mean Reprojection Error (pixels)')
            axes[2].set_title('Mean Error Comparison')
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def create_camera_network_plot(camera_poses: List[np.ndarray],
                                 connections: List[Tuple[int, int]]) -> plt.Figure:
        """
        Create network visualization of camera connections.
        
        Args:
            camera_poses: List of camera pose matrices
            connections: List of (camera_i, camera_j) connection tuples
            
        Returns:
            matplotlib Figure object
        """
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        positions = np.array([pose[:3, 3] for pose in camera_poses])
        
        # Draw camera positions
        ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                  c='red', s=100, marker='o', alpha=0.8, label='Cameras')
        
        # Draw connections
        for i, j in connections:
            if i < len(positions) and j < len(positions):
                pos_i, pos_j = positions[i], positions[j]
                ax.plot([pos_i[0], pos_j[0]], [pos_i[1], pos_j[1]], [pos_i[2], pos_j[2]],
                       'b-', alpha=0.6, linewidth=1)
        
        # Add camera labels
        for i, pos in enumerate(positions):
            ax.text(pos[0], pos[1], pos[2], f'  {i}', fontsize=8)
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Camera Network Topology')
        ax.legend()
        
        return fig
    
    @staticmethod
    def create_track_visualization(images: List[np.ndarray],
                                 tracks: Dict[int, List[Tuple[int, int]]],
                                 keypoints: List[List],
                                 num_tracks: int = 10) -> List[np.ndarray]:
        """
        Create visualization of feature tracks across images.
        
        Args:
            images: List of input images
            tracks: Dictionary of feature tracks
            keypoints: List of keypoints for each image
            num_tracks: Number of tracks to visualize
            
        Returns:
            List of images with tracks drawn
        """
        visualized_images = [img.copy() for img in images]
        
        # Select tracks to visualize
        track_ids = list(tracks.keys())[:num_tracks]
        
        # Generate random colors for tracks
        colors = [(np.random.randint(0, 255), np.random.randint(0, 255), 
                  np.random.randint(0, 255)) for _ in track_ids]
        
        for track_idx, track_id in enumerate(track_ids):
            track = tracks[track_id]
            color = colors[track_idx]
            
            # Draw track points
            track_points = {}
            for img_idx, kp_idx in track:
                if img_idx < len(keypoints) and kp_idx < len(keypoints[img_idx]):
                    keypoint = keypoints[img_idx][kp_idx]
                    point = tuple(map(int, keypoint.pt))
                    track_points[img_idx] = point
                    
                    # Draw keypoint
                    cv2.circle(visualized_images[img_idx], point, 4, color, -1)
                    cv2.circle(visualized_images[img_idx], point, 6, (255, 255, 255), 1)
            
            # Draw connections between consecutive images
            sorted_imgs = sorted(track_points.keys())
            for i in range(len(sorted_imgs) - 1):
                img_idx1, img_idx2 = sorted_imgs[i], sorted_imgs[i + 1]
                if img_idx2 == img_idx1 + 1:  # Consecutive images
                    pt1, pt2 = track_points[img_idx1], track_points[img_idx2]
                    # Draw line on both images
                    cv2.line(visualized_images[img_idx1], pt1, pt2, color, 2)
                    if img_idx2 < len(visualized_images):
                        cv2.line(visualized_images[img_idx2], pt1, pt2, color, 2)
        
        return visualized_images
    
    @staticmethod
    def create_depth_map_visualization(points_3d: np.ndarray, 
                                     camera_pose: np.ndarray,
                                     image_size: Tuple[int, int] = (800, )) -> np.ndarray:
        """
        Create depth map visualization from camera viewpoint.
        
        Args:
            points_3d: 3D points
            camera_pose: Camera pose matrix
            image_size: Output image size (width, height)
            
        Returns:
            Depth map image
        """
        # Transform points to camera coordinate system
        R = camera_pose[:3, :3]
        t = camera_pose[:3, 3]
        
        points_cam = (R.T @ (points_3d - t).T).T
        
        # Filter points in front of camera
        valid_mask = points_cam[:, 2] > 0.1
        valid_points = points_cam[valid_mask]
        
        if len(valid_points) == 0:
            return np.zeros(image_size[::-1], dtype=np.uint8)
        
        # Simple projection (assuming pinhole camera)
        fx, fy = 800, 800  # Focal lengths
        cx, cy = image_size[0] // 2, image_size[1] // 2  # Principal point
        
        u = (valid_points[:, 0] / valid_points[:, 2]) * fx + cx
        v = (valid_points[:, 1] / valid_points[:, 2]) * fy + cy
        depths = valid_points[:, 2]
        
        # Create depth map
        depth_map = np.zeros(image_size[::-1], dtype=np.float32)
        
        for i in range(len(u)):
            x, y = int(u[i]), int(v[i])
            if 0 <= x < image_size[0] and 0 <= y < image_size[1]:
                if depth_map[y, x] == 0 or depths[i] < depth_map[y, x]:
                    depth_map[y, x] = depths[i]
        
        # Normalize for visualization
        if np.max(depth_map) > 0:
            depth_map_vis = (depth_map / np.max(depth_map) * 255).astype(np.uint8)
        else:
            depth_map_vis = depth_map.astype(np.uint8)
        
        return depth_map_vis