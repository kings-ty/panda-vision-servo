"""
Optimization algorithms for SfM: Bundle Adjustment and outlier removal.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from typing import List, Tuple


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
    
