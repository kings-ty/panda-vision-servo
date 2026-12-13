"""
Optimization algorithms for SfM: Bundle Adjustment and outlier removal.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from typing import List, Tuple, Dict, Optional
import warnings


class BundleAdjustment:
    """Bundle Adjustment for global optimization of camera poses and 3D points."""
    
    def __init__(self, camera_matrix: np.ndarray):
        """
        Initialize Bundle Adjustment optimizer.
        
        Args:
            camera_matrix: 3x3 camera intrinsic matrix
        """
        self.K = camera_matrix
        
    def optimize(self, camera_poses: List[np.ndarray], points_3d: np.ndarray,
                observations: List[Tuple[int, int, np.ndarray]], 
                max_iterations: int = 100) -> Tuple[List[np.ndarray], np.ndarray, bool]:
        """
        Perform bundle adjustment optimization.
        
        Args:
            camera_poses: List of 4x4 camera pose matrices
            points_3d: Array of 3D points (N x 3)
            observations: List of (camera_idx, point_idx, 2d_point) tuples
            max_iterations: Maximum optimization iterations
            
        Returns:
            Tuple of (optimized_poses, optimized_points, success)
        """
        if not observations:
            return camera_poses, points_3d, False
            
        n_cameras = len(camera_poses)
        n_points = len(points_3d)
        
        # Convert poses to parameter vector (6 DOF per camera: rotation + translation)
        camera_params = self._poses_to_params(camera_poses)
        
        # Initial parameter vector
        initial_params = np.concatenate([camera_params.flatten(), points_3d.flatten()])
        
        try:
            # Optimize using Levenberg-Marquardt
            result = least_squares(
                self._residual_function,
                initial_params,
                args=(n_cameras, n_points, observations),
                method='lm',
                max_nfev=max_iterations,
                ftol=1e-6,
                xtol=1e-6
            )
            
            if result.success:
                # Extract optimized parameters
                camera_params_opt = result.x[:n_cameras * 6].reshape((n_cameras, 6))
                points_3d_opt = result.x[n_cameras * 6:].reshape((n_points, 3))
                
                # Convert back to pose matrices
                optimized_poses = self._params_to_poses(camera_params_opt)
                
                return optimized_poses, points_3d_opt, True
            else:
                return camera_poses, points_3d, False
                
        except Exception as e:
            print(f"Bundle adjustment failed: {e}")
            return camera_poses, points_3d, False
    
    def _poses_to_params(self, poses: List[np.ndarray]) -> np.ndarray:
        """Convert 4x4 pose matrices to 6DOF parameter vectors."""
        params = []
        for pose in poses:
            R = pose[:3, :3]
            t = pose[:3, 3]
            
            # Convert rotation matrix to rotation vector
            rvec, _ = cv2.Rodrigues(R)
            
            params.append(np.concatenate([rvec.flatten(), t]))
        
        return np.array(params)
    
    def _params_to_poses(self, params: np.ndarray) -> List[np.ndarray]:
        """Convert 6DOF parameter vectors to 4x4 pose matrices."""
        poses = []
        for i in range(len(params)):
            rvec = params[i, :3]
            tvec = params[i, 3:]
            
            # Convert rotation vector to rotation matrix
            R, _ = cv2.Rodrigues(rvec)
            
            pose = np.eye(4)
            pose[:3, :3] = R
            pose[:3, 3] = tvec
            poses.append(pose)
        
        return poses
    
    def _residual_function(self, params: np.ndarray, n_cameras: int, n_points: int,
                          observations: List[Tuple[int, int, np.ndarray]]) -> np.ndarray:
        """Compute residuals for bundle adjustment (Vectorized)."""
        # Extract camera parameters and 3D points
        camera_params = params[:n_cameras * 6].reshape((n_cameras, 6))
        points_3d = params[n_cameras * 6:].reshape((n_points, 3))
        
        residuals = []
        
        # Group observations by camera for vectorized projection
        obs_by_camera = {}
        for cam_idx, point_idx, observed_pt in observations:
            if cam_idx not in obs_by_camera:
                obs_by_camera[cam_idx] = {'point_indices': [], 'observed_pts': []}
            obs_by_camera[cam_idx]['point_indices'].append(point_idx)
            obs_by_camera[cam_idx]['observed_pts'].append(observed_pt)
            
        # Process each camera
        for cam_idx, data in obs_by_camera.items():
            if cam_idx >= n_cameras:
                continue
                
            point_indices = data['point_indices']
            observed_pts = np.array(data['observed_pts'])
            
            # Get camera pose
            rvec = camera_params[cam_idx, :3]
            tvec = camera_params[cam_idx, 3:]
            
            # Get 3D points for this camera
            cam_points_3d = points_3d[point_indices]
            
            try:
                # Vectorized projection for all points in this camera
                projected, _ = cv2.projectPoints(
                    cam_points_3d, rvec, tvec, self.K, None
                )
                projected_pts = projected.reshape(-1, 2)
                
                # Compute residuals for this batch
                batch_residuals = (observed_pts - projected_pts).flatten()
                residuals.extend(batch_residuals)
                
            except Exception:
                # Fallback for errors
                residuals.extend([0.0] * (len(point_indices) * 2))
                
        return np.array(residuals)
    
    def compute_reprojection_errors(self, camera_poses: List[np.ndarray], 
                                   points_3d: np.ndarray,
                                   observations: List[Tuple[int, int, np.ndarray]]) -> np.ndarray:
        """Compute reprojection errors for all observations."""
        errors = []
        
        for camera_idx, point_idx, observed_pt in observations:
            if camera_idx >= len(camera_poses) or point_idx >= len(points_3d):
                continue
                
            pose = camera_poses[camera_idx]
            point_3d = points_3d[point_idx]
            
            R = pose[:3, :3]
            t = pose[:3, 3]
            
            rvec, _ = cv2.Rodrigues(R)
            
            try:
                projected, _ = cv2.projectPoints(
                    point_3d.reshape(1, 1, 3), rvec, t, self.K, None
                )
                projected_pt = projected.reshape(2)
                
                error = np.linalg.norm(observed_pt - projected_pt)
                errors.append(error)
            except:
                errors.append(float('inf'))
        
        return np.array(errors)


class OutlierRemoval:
    """Various outlier removal algorithms for 3D points and observations."""
    
    @staticmethod
    def remove_statistical_outliers(points: np.ndarray, k: int = 20, 
                                   std_ratio: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove statistical outliers based on distance to k nearest neighbors.
        
        Args:
            points: Input 3D points (N x 3)
            k: Number of nearest neighbors to consider
            std_ratio: Standard deviation ratio threshold
            
        Returns:
            Tuple of (filtered_points, inlier_mask)
        """
        if len(points) < k:
            return points, np.ones(len(points), dtype=bool)
        
        # Compute distances to k nearest neighbors
        distances = cdist(points, points)
        
        # For each point, find k+1 nearest neighbors (including itself)
        mean_distances = []
        for i in range(len(points)):
            # Sort distances and take k+1 nearest (excluding self at index 0)
            sorted_distances = np.sort(distances[i])
            k_nearest = sorted_distances[1:min(k+1, len(sorted_distances))]
            mean_distances.append(np.mean(k_nearest))
        
        mean_distances = np.array(mean_distances)
        
        # Compute threshold
        global_mean = np.mean(mean_distances)
        global_std = np.std(mean_distances)
        threshold = global_mean + std_ratio * global_std
        
        # Filter outliers
        inlier_mask = mean_distances < threshold
        filtered_points = points[inlier_mask]
        
        return filtered_points, inlier_mask
    
    @staticmethod
    def remove_radius_outliers(points: np.ndarray, radius: float, 
                              min_neighbors: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove radius outliers - points with fewer than min_neighbors within radius.
        
        Args:
            points: Input 3D points (N x 3)
            radius: Search radius
            min_neighbors: Minimum number of neighbors required
            
        Returns:
            Tuple of (filtered_points, inlier_mask)
        """
        if len(points) < min_neighbors:
            return points, np.ones(len(points), dtype=bool)
        
        distances = cdist(points, points)
        
        inlier_mask = np.zeros(len(points), dtype=bool)
        for i in range(len(points)):
            neighbors_count = np.sum(distances[i] < radius) - 1  # Exclude self
            if neighbors_count >= min_neighbors:
                inlier_mask[i] = True
        
        filtered_points = points[inlier_mask]
        return filtered_points, inlier_mask
    
    @staticmethod
    def remove_percentile_outliers(points: np.ndarray, 
                                  percentile: float = 95) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove outliers based on distance percentile from centroid.
        
        Args:
            points: Input 3D points (N x 3)
            percentile: Percentile threshold (e.g., 95 keeps 95% of points)
            
        Returns:
            Tuple of (filtered_points, inlier_mask)
        """
        if len(points) < 10:
            return points, np.ones(len(points), dtype=bool)
        
        # Calculate centroid
        centroid = np.mean(points, axis=0)
        
        # Calculate distances from centroid
        distances = np.linalg.norm(points - centroid, axis=1)
        
        # Compute threshold
        threshold = np.percentile(distances, percentile)
        
        # Filter points
        inlier_mask = distances <= threshold
        filtered_points = points[inlier_mask]
        
        return filtered_points, inlier_mask
    
    @staticmethod
    def remove_reprojection_outliers(observations: List[Tuple[int, int, np.ndarray]],
                                   camera_poses: List[np.ndarray],
                                   points_3d: np.ndarray,
                                   camera_matrix: np.ndarray,
                                   threshold: float = 5.0) -> List[Tuple[int, int, np.ndarray]]:
        """
        Remove observations with high reprojection error.
        
        Args:
            observations: List of (camera_idx, point_idx, 2d_point) tuples
            camera_poses: Camera poses
            points_3d: 3D points
            camera_matrix: Camera intrinsic matrix
            threshold: Reprojection error threshold in pixels
            
        Returns:
            Filtered observations list
        """
        filtered_observations = []
        
        for camera_idx, point_idx, observed_pt in observations:
            if camera_idx >= len(camera_poses) or point_idx >= len(points_3d):
                continue
            
            pose = camera_poses[camera_idx]
            point_3d = points_3d[point_idx]
            
            R = pose[:3, :3]
            t = pose[:3, 3]
            
            try:
                rvec, _ = cv2.Rodrigues(R)
                projected, _ = cv2.projectPoints(
                    point_3d.reshape(1, 1, 3), rvec, t, camera_matrix, None
                )
                projected_pt = projected.reshape(2)
                
                error = np.linalg.norm(observed_pt - projected_pt)
                
                if error < threshold:
                    filtered_observations.append((camera_idx, point_idx, observed_pt))
                    
            except:
                # Skip if projection fails
                continue
        
        return filtered_observations
    
    @staticmethod
    def remove_depth_outliers(points_3d: np.ndarray, camera_poses: List[np.ndarray],
                            min_depth: float = 0.1, max_depth: float = 100.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove points that are too close or too far from any camera.
        
        Args:
            points_3d: 3D points
            camera_poses: Camera poses
            min_depth: Minimum allowed depth
            max_depth: Maximum allowed depth
            
        Returns:
            Tuple of (filtered_points, inlier_mask)
        """
        inlier_mask = np.ones(len(points_3d), dtype=bool)
        
        for i, point in enumerate(points_3d):
            valid_depth = False
            
            for pose in camera_poses:
                # Transform point to camera coordinate system
                R = pose[:3, :3]
                t = pose[:3, 3]
                
                # Point in camera coordinates
                point_cam = R.T @ (point - t)
                depth = point_cam[2]
                
                if min_depth <= depth <= max_depth:
                    valid_depth = True
                    break
            
            if not valid_depth:
                inlier_mask[i] = False
        
        filtered_points = points_3d[inlier_mask]
        return filtered_points, inlier_mask