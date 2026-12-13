"""
Geometric estimation algorithms for SfM.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import warnings


class GeometryEstimator:
    """Geometric estimation for camera poses and 3D structure."""
    
    def __init__(self, camera_matrix: np.ndarray):
        """
        Initialize geometry estimator.
        
        Args:
            camera_matrix: 3x3 camera intrinsic matrix
        """
        self.K = camera_matrix
        
    def estimate_pose(self, kp1: List, kp2: List, matches: List[cv2.DMatch],
                     method='essential') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Estimate relative camera pose between two views.
        
        Args:
            kp1, kp2: Keypoints from both images
            matches: Feature matches
            method: Estimation method ('essential', 'fundamental', 'homography')
            
        Returns:
            Tuple of (rotation_matrix, translation_vector, inlier_mask)
        """
        if len(matches) < 8:
            raise ValueError("Need at least 8 matches for pose estimation")
        
        # Extract matched points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
        
        if method == 'essential':
            return self._estimate_pose_essential(pts1, pts2)
        elif method == 'fundamental':
            return self._estimate_pose_fundamental(pts1, pts2)
        elif method == 'homography':
            return self._estimate_pose_homography(pts1, pts2)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _estimate_pose_essential(self, pts1: np.ndarray, pts2: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate pose using Essential Matrix."""
        pts1 = np.ascontiguousarray(pts1, dtype=np.float32).reshape(-1, 1, 2)
        pts2 = np.ascontiguousarray(pts2, dtype=np.float32).reshape(-1, 1, 2)
        
        # Estimate Essential Matrix
        E, mask = cv2.findEssentialMat(pts1, pts2, self.K, 
                                      method=cv2.RANSAC,
                                      prob=0.999, 
                                      threshold=1.0)
        
        if E is None:
            return np.eye(3), np.zeros(3), np.zeros(len(pts1), dtype=bool)
        
        # Recover pose from Essential Matrix
        _, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, self.K, mask=mask)
        
        # Combine masks
        if mask is not None and pose_mask is not None:
            final_mask = (mask.flatten() > 0) & (pose_mask.flatten() > 0)
        else:
            final_mask = np.ones(len(pts1), dtype=bool)
        
        return R, t.flatten(), final_mask
    
    def _estimate_pose_fundamental(self, pts1: np.ndarray, pts2: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate pose using Fundamental Matrix (for uncalibrated cameras)."""
        # This is a simplified version - in practice, you'd need to handle
        # the ambiguity in pose recovery from fundamental matrix
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)
        
        if F is None:
            return np.eye(3), np.zeros(3), np.zeros(len(pts1), dtype=bool)
        
        # Convert to Essential Matrix (requires known intrinsics)
        E = self.K.T @ F @ self.K
        
        pts1_norm = cv2.undistortPoints(pts1.reshape(-1, 1, 2), self.K, None)
        pts2_norm = cv2.undistortPoints(pts2.reshape(-1, 1, 2), self.K, None)
        
        _, R, t, pose_mask = cv2.recoverPose(E, pts1_norm, pts2_norm, np.eye(3))
        
        final_mask = mask.flatten() > 0 if mask is not None else np.ones(len(pts1), dtype=bool)
        
        return R, t.flatten(), final_mask
    
    def _estimate_pose_homography(self, pts1: np.ndarray, pts2: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate pose using Homography (for planar scenes)."""
        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC)
        
        if H is None:
            return np.eye(3), np.zeros(3), np.zeros(len(pts1), dtype=bool)
        
        # Decompose homography to get pose
        # This requires known camera intrinsics
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            num_solutions, Rs, ts, normals = cv2.decomposeHomographyMat(H, self.K)
        
        if num_solutions > 0:
            # Take the first solution (in practice, you'd choose the best one)
            R = Rs[0]
            t = ts[0].flatten()
        else:
            R = np.eye(3)
            t = np.zeros(3)
        
        final_mask = mask.flatten() > 0 if mask is not None else np.ones(len(pts1), dtype=bool)
        
        return R, t, final_mask
    
    def triangulate_points(self, R: np.ndarray, t: np.ndarray, 
                          kp1: List, kp2: List, matches: List[cv2.DMatch],
                          mask: np.ndarray = None) -> np.ndarray:
        """
        Triangulate 3D points from stereo correspondences.
        
        Args:
            R, t: Relative camera pose
            kp1, kp2: Keypoints from both images
            matches: Feature matches
            mask: Inlier mask (optional)
            
        Returns:
            3D points in homogeneous coordinates
        """
        # Extract matched points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).T
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).T
        
        # Apply mask if provided
        if mask is not None:
            pts1 = pts1[:, mask]
            pts2 = pts2[:, mask]
        
        # Create projection matrices
        P1 = self.K @ np.hstack((np.eye(3), np.zeros((3, 1))))
        P2 = self.K @ np.hstack((R, t.reshape(3, 1)))
        
        # Triangulate points
        points_4d = cv2.triangulatePoints(P1, P2, pts1, pts2)
        
        # Convert to 3D (normalize by w)
        points_3d = points_4d[:3] / points_4d[3]
        
        return points_3d.T
    
    def estimate_pose_pnp(self, points_3d: np.ndarray, points_2d: np.ndarray,
                         method=cv2.SOLVEPNP_ITERATIVE) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Estimate camera pose from 3D-2D correspondences using PnP.
        
        Args:
            points_3d: 3D points in world coordinates
            points_2d: Corresponding 2D image points
            method: PnP algorithm to use
            
        Returns:
            Tuple of (rotation_vector, translation_vector, inlier_mask)
        """
        if len(points_3d) < 4:
            raise ValueError("Need at least 4 3D-2D correspondences for PnP")
        
        # Solve PnP with RANSAC
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            points_3d.reshape(-1, 1, 3).astype(np.float32),
            points_2d.reshape(-1, 1, 2).astype(np.float32),
            self.K,
            None,  # No distortion for now
            reprojectionError=5.0,
            confidence=0.99
        )
        
        if not success:
            return np.zeros(3), np.zeros(3), np.array([])
        
        # Create inlier mask
        inlier_mask = np.zeros(len(points_3d), dtype=bool)
        if inliers is not None:
            inlier_mask[inliers.flatten()] = True
        
        return rvec.flatten(), tvec.flatten(), inlier_mask
    
    def check_triangulation_angle(self, R: np.ndarray, t: np.ndarray,
                                 pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
        """
        Check triangulation angles for point quality assessment.
        
        Args:
            R, t: Camera pose
            pts1, pts2: Corresponding image points
            
        Returns:
            Array of triangulation angles in degrees
        """
        # Camera centers
        C1 = np.zeros(3)
        C2 = -R.T @ t
        
        angles = []
        for i in range(len(pts1)):
            # Rays from cameras to points (simplified)
            ray1 = np.array([pts1[i, 0], pts1[i, 1], self.K[0, 0]])
            ray2 = np.array([pts2[i, 0], pts2[i, 1], self.K[0, 0]])
            
            ray1 = ray1 / np.linalg.norm(ray1)
            ray2 = R.T @ (ray2 / np.linalg.norm(ray2))
            
            # Angle between rays
            cos_angle = np.clip(np.dot(ray1, ray2), -1, 1)
            angle = np.arccos(cos_angle) * 180 / np.pi
            angles.append(min(angle, 180 - angle))  # Take acute angle
        
        return np.array(angles)
    
    def compute_reprojection_error(self, points_3d: np.ndarray, points_2d: np.ndarray,
                                  R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Compute reprojection errors for 3D-2D correspondences.
        
        Args:
            points_3d: 3D points
            points_2d: Corresponding 2D image points
            R, t: Camera pose (rotation matrix and translation vector)
            
        Returns:
            Array of reprojection errors
        """
        # Convert rotation matrix to vector
        rvec, _ = cv2.Rodrigues(R)
        
        # Project 3D points
        projected_2d, _ = cv2.projectPoints(points_3d.reshape(-1, 1, 3),
                                           rvec, t.reshape(3, 1),
                                           self.K, None)
        
        # Compute errors
        projected_2d = projected_2d.reshape(-1, 2)
        errors = np.linalg.norm(points_2d - projected_2d, axis=1)
        
        return errors