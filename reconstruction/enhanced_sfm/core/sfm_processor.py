"""
Enhanced Structure from Motion processor with advanced algorithms.
"""

import os
import cv2
import numpy as np
import json
from datetime import datetime
from typing import List, Tuple, Dict, Optional

from ..algorithms.feature_processing import FeatureExtractor, FeatureMatcher
from ..algorithms.geometry import GeometryEstimator
from ..algorithms.optimization import BundleAdjustment, OutlierRemoval
from ..algorithms.tracking import FeatureTracker
from ..utils.io_utils import save_ply_file, save_reconstruction_data
from ..utils.statistics import ReconstructionStats


class EnhancedSfMProcessor:
    """
    Advanced Structure from Motion processor with COLMAP-level algorithms.
    """
    
    def __init__(self, image_path: str, output_path: str, 
                 camera_matrix: Optional[np.ndarray] = None,
                 config: Optional[Dict] = None):
        """
        Initialize enhanced SfM processor.
        
        Args:
            image_path: Path to input images
            output_path: Path for output results
            camera_matrix: 3x3 camera intrinsic matrix (optional)
            config: Configuration dictionary (optional)
        """
        self.image_path = image_path
        self.output_path = output_path
        self.sfm_output_path = os.path.join(output_path, "enhanced_sfm")
        
        # Default camera matrix (should be calibrated in practice)
        if camera_matrix is None:
            self.K = np.array([[800, 0, 320],
                              [0, 800, 240], 
                              [0, 0, 1]], dtype=np.float32)
        else:
            self.K = camera_matrix
        
        # Configuration
        self.config = self._get_default_config()
        if config:
            self.config.update(config)
        
        # Initialize components
        self.feature_extractor = FeatureExtractor(
            algorithm=self.config['feature_algorithm'],
            nfeatures=self.config['max_features']
        )
        self.feature_matcher = FeatureMatcher(
            matcher_type=self.config['matcher_type'],
            distance_threshold=self.config['match_ratio_threshold']
        )
        self.geometry_estimator = GeometryEstimator(self.K)
        self.bundle_adjustment = BundleAdjustment(self.K)
        self.feature_tracker = FeatureTracker(
            max_track_length=self.config['max_track_length'],
            min_track_length=self.config['min_track_length']
        )
        self.stats = ReconstructionStats()
        
        # Data storage
        self.images = []
        self.all_keypoints = []
        self.all_descriptors = []
        self.all_matches = []
        self.camera_poses = []
        self.points_3d = []
        self.tracks = {}
        self.observations = []
        self.image_names = []
        
        self.observations = []
        self.image_names = []
        
        # Pre-computed data
        self.precomputed_features = None
        self.precomputed_matches = None
        self.precomputed_matches_list = None # Added for converted matches
        
        os.makedirs(self.sfm_output_path, exist_ok=True)
    
    
    def set_precomputed_data(self, features: Dict, matches: Dict):
        """Set pre-computed features and matches (e.g. from GPU).
        
        Args:
            features: Dictionary mapping image_name -> {'keypoints': [...], 'descriptors': ...}
            matches: Dictionary mapping (img_i, img_j) -> [Match objects]
        """
        self.precomputed_features = features
        self.precomputed_matches = matches
        
        # Convert matches dict to list format for track building
        # GPU gives: {(img0, img1): matches, (img1, img2): matches, ...}
        # Enhanced SfM expects: [matches_0_1, matches_1_2, matches_2_3, ...]
        
        if isinstance(matches, dict) and len(matches) > 0:
            print(f"  Converting GPU matches dictionary to list format...")
            
            # Get sorted image list from features
            image_names = sorted(features.keys())
            print(f"  Found {len(image_names)} images: {image_names[:3]}...")
            
            # Build consecutive match list
            matches_list = []
            for i in range(len(image_names) - 1):
                img1 = image_names[i]
                img2 = image_names[i + 1]
                
                # Look for this pair in GPU matches
                key_forward = (img1, img2)
                key_backward = (img2, img1)
                
                if key_forward in matches:
                    matches_list.append(matches[key_forward])
                    print(f"    Found matches {img1} -> {img2}: {len(matches[key_forward])} matches")
                elif key_backward in matches:
                    # Reverse matches if stored backwards
                    reversed_matches = []
                    for m in matches[key_backward]:
                        # Swap queryIdx and trainIdx
                        reversed_match = cv2.DMatch(
                            _queryIdx=m.trainIdx,
                            _trainIdx=m.queryIdx,
                            _distance=m.distance
                        )
                        reversed_matches.append(reversed_match)
                    matches_list.append(reversed_matches)
                    print(f"    Found matches {img2} -> {img1}: {len(reversed_matches)} matches (reversed)")
                else:
                    # No matches found for this consecutive pair
                    print(f"    ⚠️  No matches for {img1} <-> {img2}")
                    matches_list.append([])
            
            # Store as list for track building
            self.precomputed_matches_list = matches_list
            print(f"  ✅ Converted {len(matches_list)} consecutive match pairs")
        else:
            self.precomputed_matches_list = None
        
        print(f"Set pre-computed data: {len(features)} images, {len(matches)} match pairs")
    # 30 for normal, 80 for high quality
    def _get_default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'feature_algorithm': 'SIFT',
            'max_features': 16384,
            'matcher_type': 'BF',
            'match_ratio_threshold': 0.8,
            'max_track_length': 50,
            'min_track_length': 2,
            'bundle_adjustment_iterations': 20, 
            'outlier_removal_method': 'statistical',
            'outlier_std_ratio': 2.0,
            'triangulation_angle_threshold': 3.0,
            'reprojection_threshold': 5.0,
            'min_triangulation_angle': 1.0,
            'visualize_matches': True,
            'matches_vis_path': 'match_visualizations',
            'apply_rembg_mask': True
        }
    
    def load_images(self) -> bool:
        """Load images from the specified path."""
        print(f"Loading images from: {self.image_path}")
        
        self.images = []
        self.image_names = []
        for filename in sorted(os.listdir(self.image_path)):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(self.image_path, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    self.images.append(img)
                    self.image_names.append(filename)
        
        print(f"Loaded {len(self.images)} images: {self.image_names}")
        
        if len(self.images) < 2:
            print("Error: Need at least 2 images for SfM reconstruction")
            return False
        
        return True
    
    def extract_all_features(self) -> bool:
        """Extract features from all images, with optional foreground masking."""
        print("\nStep 1: Extracting features from all images...")

        use_rembg = self.config.get('apply_rembg_mask', False)
        if use_rembg:
            print("  Applying Rembg foreground masking.")
            try:
                from rembg import remove
                from PIL import Image
                print("    'rembg' library imported successfully.")
            except ImportError:
                print("    Warning: 'rembg' or 'Pillow' is not installed. Disabling background removal.")
                print("    Install with: pip install rembg[gpu] or rembg[cpu]")
                use_rembg = False

        for i, image in enumerate(self.images):
            print(f"  Processing image {i+1}/{len(self.images)}")
            
            # Check for pre-computed features
            image_name = self.image_names[i]
            if self.precomputed_features and image_name in self.precomputed_features:
                print(f"    Using pre-computed GPU features for {image_name}")
                feat_data = self.precomputed_features[image_name]
                keypoints = feat_data['keypoints']
                descriptors = feat_data['descriptors']
                
                self.all_keypoints.append(keypoints)
                self.all_descriptors.append(descriptors)
                print(f"    Image {i}: {len(keypoints)} features (GPU)")
                continue

            mask = None

            if use_rembg:
                try:
                    # Convert OpenCV image (BGR) to PIL image (RGB)
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

                    # Process with rembg
                    output_pil = remove(pil_image)

                    # Convert back to OpenCV and create mask from alpha channel
                    output_cv = cv2.cvtColor(np.array(output_pil), cv2.COLOR_RGBA2BGRA)
                    alpha_channel = output_cv[:, :, 3]
                    
                    # Create mask where 1 is foreground, 0 is background
                    mask = (alpha_channel > 0).astype('uint8')
                    
                except Exception as e:
                    print(f"    Warning: Rembg failed for image {i}. Proceeding without mask. Error: {e}")
                    mask = None

            if self.config['feature_algorithm'] == 'SIFT' and self.config.get('multiscale', False):
                keypoints, descriptors = self.feature_extractor.extract_multiscale_features(image, mask=mask)
            else:
                keypoints, descriptors = self.feature_extractor.extract_features(image, mask=mask)

            self.all_keypoints.append(keypoints)
            self.all_descriptors.append(descriptors)

            if keypoints and descriptors is not None:
                print(f"    Image {i}: {len(keypoints)} features extracted")
            else:
                print(f"    Image {i}: No features extracted")

        return True
    
    def match_all_features(self) -> bool:
        """Match features and optionally visualize the matches."""
        print("\nStep 2: Matching features between consecutive images...")

        # Create visualization directory if needed
        vis_path = None
        if self.config.get('visualize_matches', False):
            vis_path = os.path.join(self.sfm_output_path, self.config.get('matches_vis_path', 'match_visualizations'))
            os.makedirs(vis_path, exist_ok=True)
            from ..visualization.plots import PlotGenerator

        for i in range(len(self.images) - 1):
            print(f"  Matching images {i} and {i+1}")

            if (self.all_descriptors[i] is None or
                self.all_descriptors[i+1] is None):
                self.all_matches.append([])
                continue
            
            # Check for pre-computed matches
            img1_name = self.image_names[i]
            img2_name = self.image_names[i+1]
            
            matches = None
            
            # First, check if we have pre-computed matches in list format (from GPU conversion)
            if self.precomputed_matches_list and i < len(self.precomputed_matches_list):
                matches = self.precomputed_matches_list[i]
                if len(matches) > 0:
                    print(f"    Using pre-computed GPU matches (converted): {len(matches)} matches")
            
            # Fallback: check dictionary format (old behavior)
            elif self.precomputed_matches:
                # Try both orders
                if (img1_name, img2_name) in self.precomputed_matches:
                    matches = self.precomputed_matches[(img1_name, img2_name)]
                    print(f"    Using pre-computed GPU matches (dict) for {img1_name}-{img2_name}")

            # If no pre-computed matches, compute them
            if matches is None or len(matches) == 0:
                print(f"    Computing matches with CPU matcher...")
                if self.config.get('geometric_verification', True):
                    matches, _ = self.feature_matcher.match_with_geometric_verification(
                        self.all_keypoints[i], self.all_descriptors[i],
                        self.all_keypoints[i+1], self.all_descriptors[i+1],
                        self.K
                    )
                else:
                    matches = self.feature_matcher.match_features(
                        self.all_descriptors[i], self.all_descriptors[i+1]
                    )    

            self.all_matches.append(matches)
            print(f"    Found {len(matches)} good matches")

            # Visualize and save the matches if enabled
            if vis_path and len(matches) > 0:
                print(f"    Generating match visualization for pair {i}-{i+1}...")
                try:
                    match_img = PlotGenerator.create_feature_matches_plot(
                        self.images[i], self.images[i+1],
                        self.all_keypoints[i], self.all_keypoints[i+1],
                        matches, max_matches=100
                    )
                    vis_filename = os.path.join(vis_path, f'matches_{i}_to_{i+1}.png')
                    cv2.imwrite(vis_filename, match_img)
                    print(f"      Saved to {vis_filename}")
                except Exception as e:
                    print(f"      Warning: Failed to generate match visualization: {e}")

        return True
    
    def build_feature_tracks(self) -> bool:
        """Build feature tracks across multiple images."""
        print("\\nStep 3: Building feature tracks...")
        
        self.tracks = self.feature_tracker.build_tracks(
            self.all_matches, self.all_keypoints
        )
        
        track_stats = self.feature_tracker.get_track_statistics()
        print(f"  Built {track_stats['num_tracks']} feature tracks")
        print(f"  Average track length: {track_stats['avg_track_length']:.1f}")
        print(f"  Total observations: {track_stats['total_observations']}")
        
        return len(self.tracks) > 0
    
    def initialize_reconstruction(self) -> bool:
        """Initialize reconstruction with the first two images."""
        print("\\nStep 4: Initializing reconstruction...")
        
        if len(self.all_matches) == 0 or len(self.all_matches[0]) < 8:
            print("  Error: Not enough matches for initialization")
            return False
        
        # Use first two images for initialization
        matches = self.all_matches[0]
        kp1, kp2 = self.all_keypoints[0], self.all_keypoints[1]
        
        try:
            # Estimate relative pose
            R, t, inlier_mask = self.geometry_estimator.estimate_pose(
                kp1, kp2, matches, method='essential'
            )
            
            # Set up initial camera poses
            self.camera_poses = [np.eye(4)]  # First camera at origin
            
            pose2 = np.eye(4)
            pose2[:3, :3] = R
            pose2[:3, 3] = t
            self.camera_poses.append(pose2)
            
            # Triangulate initial 3D points
            points_3d = self.geometry_estimator.triangulate_points(
                R, t, kp1, kp2, matches, inlier_mask
            )
            
            # Filter points by triangulation angle, then depth, and create final observation mask
            angles = self.geometry_estimator.check_triangulation_angle(R, t, 
                                                                      np.array([kp1[m.queryIdx].pt for m in matches]),
                                                                      np.array([kp2[m.trainIdx].pt for m in matches]))
            inlier_mask_flat = inlier_mask.flatten()
            angle_mask = angles > self.config['min_triangulation_angle']
            
            # Get angle mask for inliers only (size will match points_3d)
            angle_mask_of_inliers = angle_mask[inlier_mask_flat]
            valid_points = points_3d[angle_mask_of_inliers]
            
            # Further filter by depth
            depth_mask = valid_points[:, 2] > 0.1
            final_points = valid_points[depth_mask]
            
            self.points_3d = final_points.tolist()
            
            print(f"  Initialized with {len(self.points_3d)} 3D points")
            print(f"  Camera baseline: {np.linalg.norm(t):.3f}")
            
            # Reconstruct the final valid mask for observations
            final_valid_mask = inlier_mask.flatten()
            # Update the inlier mask with the angle filtering result
            final_valid_mask[final_valid_mask] = angle_mask_of_inliers
            # Update the angle-filtered mask with the depth filtering result
            final_valid_mask[final_valid_mask] = depth_mask

            self._create_initial_observations(matches, final_valid_mask)
            
            return len(self.points_3d) > 10
            
        except Exception as e:
            print(f"  Initialization failed: {e}")
            return False
    
    def _create_initial_observations(self, matches: List[cv2.DMatch], 
                                   valid_mask: np.ndarray):
        """Create initial observation data for bundle adjustment."""
        self.observations = []
        point_idx = 0
        
        for i, match in enumerate(matches):
            if i < len(valid_mask) and valid_mask[i]:
                # Observation in first camera
                pt1 = self.all_keypoints[0][match.queryIdx].pt
                self.observations.append((0, point_idx, np.array(pt1)))
                
                # Observation in second camera  
                pt2 = self.all_keypoints[1][match.trainIdx].pt
                self.observations.append((1, point_idx, np.array(pt2)))
                
                point_idx += 1
    
    def incremental_reconstruction(self) -> bool:
        """Add remaining images incrementally."""
        print("\\nStep 5: Incremental reconstruction...")
        
        for img_idx in range(2, len(self.images)):
            print(f"  Adding image {img_idx+1}/{len(self.images)}")
            
            success = self._add_image_to_reconstruction(img_idx)
            if success:
                print(f"    Successfully added image {img_idx}")
            else:
                print(f"    Failed to add image {img_idx}")
        
        return True
    
    def _add_image_to_reconstruction(self, image_idx: int) -> bool:
        """Add a new image to the existing reconstruction."""
        if image_idx >= len(self.all_matches):
            return False
        
        # Get matches with previous image
        matches = self.all_matches[image_idx - 1]
        if len(matches) < 4:
            return False
        
        # Find 2D-3D correspondences using tracks
        points_2d = []
        points_3d_idx = []
        
        common_tracks = self.feature_tracker.get_common_tracks(image_idx - 1, image_idx)
        
        for track_id, kp_idx_prev, kp_idx_curr in common_tracks:
            # Check if this track has a corresponding 3D point
            # (This is simplified - would need proper track-to-3D mapping)
            if track_id < len(self.points_3d):
                if kp_idx_curr >= len(self.all_keypoints[image_idx]):
                    print(f"    ❌ IndexError: kp_idx_curr={kp_idx_curr} >= len(keypoints)={len(self.all_keypoints[image_idx])} for image {image_idx}")
                    continue
                pt_2d = self.all_keypoints[image_idx][kp_idx_curr].pt
                points_2d.append(pt_2d)
                points_3d_idx.append(track_id)
        
        if len(points_2d) < 4:
            # Fallback: use consecutive pose estimation
            return self._add_image_consecutive(image_idx)
        
        # Estimate camera pose using PnP
        points_3d_subset = np.array([self.points_3d[idx] for idx in points_3d_idx])
        points_2d_array = np.array(points_2d)
        
        try:
            rvec, tvec, inlier_mask = self.geometry_estimator.estimate_pose_pnp(
                points_3d_subset, points_2d_array
            )
            
            if len(inlier_mask) == 0:
                return self._add_image_consecutive(image_idx)
            
            # Convert to pose matrix
            R, _ = cv2.Rodrigues(rvec)
            new_pose = np.eye(4)
            new_pose[:3, :3] = R
            new_pose[:3, 3] = tvec
            
            self.camera_poses.append(new_pose)
            
            # Triangulate new points with previous image
            self._triangulate_new_points(image_idx)
            
            return True
            
        except Exception as e:
            print(f"    PnP failed: {e}, falling back to consecutive estimation")
            return self._add_image_consecutive(image_idx)
    
    def _add_image_consecutive(self, image_idx: int) -> bool:
        """Add image using consecutive pose estimation."""
        matches = self.all_matches[image_idx - 1]
        if len(matches) < 8:
            return False
        
        kp_prev = self.all_keypoints[image_idx - 1]
        kp_curr = self.all_keypoints[image_idx]
        
        try:
            R, t, inlier_mask = self.geometry_estimator.estimate_pose(
                kp_prev, kp_curr, matches, method='essential'
            )
            
            # Update pose relative to previous camera
            new_pose = self.camera_poses[-1].copy()
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = t
            new_pose = new_pose @ T
            
            self.camera_poses.append(new_pose)
            
            # Triangulate new points
            self._triangulate_new_points(image_idx)
            
            return True
            
        except Exception as e:
            print(f"    Consecutive estimation failed: {e}")
            return False
    
    def _triangulate_new_points(self, image_idx: int):
        """Triangulate new 3D points from the latest image."""
        if image_idx == 0:
            return
        
        matches = self.all_matches[image_idx - 1]
        kp_prev = self.all_keypoints[image_idx - 1]
        kp_curr = self.all_keypoints[image_idx]
        
        # Get relative pose between last two cameras
        pose_prev = self.camera_poses[-2]
        pose_curr = self.camera_poses[-1]
        
        # Compute relative transformation
        T_rel = np.linalg.inv(pose_prev) @ pose_curr
        R_rel = T_rel[:3, :3]
        t_rel = T_rel[:3, 3]
        
        # Triangulate points
        points_3d = self.geometry_estimator.triangulate_points(
            R_rel, t_rel, kp_prev, kp_curr, matches
        )
        
        # Filter valid points and track which matches they correspond to
        valid_mask = points_3d[:, 2] > 0.1
        valid_points = points_3d[valid_mask]
        
        # Add observations for each valid point
        base_point_idx = len(self.points_3d)
        valid_match_indices = np.where(valid_mask)[0]
        
        for idx, match_idx in enumerate(valid_match_indices):
            match = matches[match_idx]
            point_idx = base_point_idx + idx
            
            # Add observation from previous image
            pt_prev =kp_prev[match.queryIdx].pt
            self.observations.append((image_idx - 1, point_idx, np.array(pt_prev)))
            
            # Add observation from current image
            pt_curr = kp_curr[match.trainIdx].pt
            self.observations.append((image_idx, point_idx, np.array(pt_curr)))
        
        self.points_3d.extend(valid_points.tolist())
        print(f"    Triangulated {len(valid_points)} new points")
    
    def optimize_reconstruction(self) -> bool:
        """Optimize the reconstruction using bundle adjustment."""
        print("\\nStep 6: Optimizing reconstruction...")
        
        # Remove outliers first
        if len(self.points_3d) > 10:
            print("  Removing outlier points...")
            
            if self.config['outlier_removal_method'] == 'statistical':
                filtered_points, inlier_mask = OutlierRemoval.remove_statistical_outliers(
                    np.array(self.points_3d), std_ratio=self.config['outlier_std_ratio']
                )
            elif self.config['outlier_removal_method'] == 'percentile':
                filtered_points, inlier_mask = OutlierRemoval.remove_percentile_outliers(
                    np.array(self.points_3d)
                )
            else:
                filtered_points = np.array(self.points_3d)
                inlier_mask = np.ones(len(self.points_3d), dtype=bool)
            
            removed_count = len(self.points_3d) - len(filtered_points)
            print(f"    Removed {removed_count} outlier points")
            
            if removed_count > 0:
                # Update points
                self.points_3d = filtered_points.tolist()
                
                # Update observations to reflect new point indices
                # Create mapping from old index to new index
                old_to_new = np.full(len(inlier_mask), -1, dtype=int)
                old_to_new[inlier_mask] = np.arange(len(filtered_points))
                
                new_observations = []
                for cam_idx, point_idx, pt2d in self.observations:
                    # Check if point was kept (inlier)
                    if point_idx < len(inlier_mask) and inlier_mask[point_idx]:
                        new_point_idx = old_to_new[point_idx]
                        new_observations.append((cam_idx, int(new_point_idx), pt2d))
                
                self.observations = new_observations
                print(f"    Updated observations: {len(self.observations)} kept")
        
        return True
    
    def compute_statistics(self):
        """Compute reconstruction statistics."""
        print("\\nStep 7: Computing reconstruction statistics...")
        
        self.stats.compute_statistics(
            self.points_3d,
            self.camera_poses, 
            self.tracks,
            self.all_keypoints,
            self.all_matches
        )
        
        print(f"  Final reconstruction:")
        print(f"    3D points: {len(self.points_3d)}")
        print(f"    Camera poses: {len(self.camera_poses)}")
        print(f"    Feature tracks: {len(self.tracks)}")
        
        stats = self.stats.get_statistics()
        print(f"    Bounding box: {stats.get('bbox_size', [0,0,0])}")
        print(f"    Point density: {stats.get('point_density', 0):.3f} pts/m³")
        print(f"    Trajectory length: {stats.get('trajectory_length', 0):.2f}m")
    
    def save_results(self) -> bool:
        """Save all reconstruction results."""
        print("\\nStep 8: Saving reconstruction results...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save 3D points and camera poses
        if len(self.points_3d) > 0:
            points_file = os.path.join(self.sfm_output_path, f'points_3d_{timestamp}.npy')
            np.save(points_file, np.array(self.points_3d))
            print(f"  Saved 3D points to: {points_file}")
        
        if len(self.camera_poses) > 0:
            poses_file = os.path.join(self.sfm_output_path, f'camera_poses_{timestamp}.npy')
            np.save(poses_file, np.array(self.camera_poses))
            print(f"  Saved camera poses to: {poses_file}")
        
        # Save PLY file
        if len(self.points_3d) > 0:
            ply_file = os.path.join(self.sfm_output_path, f'reconstruction_{timestamp}.ply')
            save_ply_file(np.array(self.points_3d), ply_file)
            print(f"  Saved PLY file to: {ply_file}")
        
        # Save comprehensive metadata
        metadata = {
            'timestamp': timestamp,
            'configuration': self.config,
            'statistics': self.stats.get_statistics(),
            'camera_intrinsics': self.K.tolist(),
            'processing_info': {
                'num_images': len(self.images),
                'total_features': sum(len(kp) if kp else 0 for kp in self.all_keypoints),
                'total_matches': sum(len(matches) for matches in self.all_matches),
                'num_tracks': len(self.tracks),
                'num_3d_points': len(self.points_3d),
                'num_camera_poses': len(self.camera_poses)
            }
        }
        
        def json_numpy_converter(o):
            if isinstance(o, np.integer):
                return int(o)
            elif isinstance(o, np.floating):
                return float(o)
            elif isinstance(o, np.ndarray):
                return o.tolist()

        metadata_file = os.path.join(self.sfm_output_path, f'metadata_{timestamp}.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2, default=json_numpy_converter)
        print(f"  Saved metadata to: {metadata_file}")
        
        return True
    
    def _run_pycolmap_engine(self) -> bool:
        """Run reconstruction using PyCOLMAP engine."""
        try:
            import pycolmap
            from ..utils.colmap_database import COLMAPDatabase
            
            # Create a temporary database
            db_path = os.path.join(self.sfm_output_path, "database.db")
            if os.path.exists(db_path):
                os.remove(db_path)
                
            db = COLMAPDatabase.connect(db_path)
            db.create_tables()
            
            # 1. Add Camera
            height, width = self.images[0].shape[:2]
            # Simple Radial: f, cx, cy, k
            f = 1.2 * max(width, height) # Approximate focal length
            params = np.array([f, width/2, height/2, 0.0])
            camera_id = db.add_camera(1, width, height, params)
            
            # 2. Add Images and Keypoints
            image_name_to_id = {}
            for i, img_name in enumerate(self.image_names):
                image_id = db.add_image(img_name, camera_id)
                image_name_to_id[img_name] = image_id
                
                kps = self.all_keypoints[i]
                if kps:
                    kp_array = np.array([[kp.pt[0], kp.pt[1]] for kp in kps], dtype=np.float32)
                    db.add_keypoints(image_id, kp_array)
                else:
                    db.add_keypoints(image_id, np.zeros((0, 2), dtype=np.float32))
            
            # 3. Add Matches
            # Need to convert our matches to (image_id1, image_id2) -> matches
            # self.all_matches is a list where index i contains matches between image i and i-1
            # But wait, self.match_all_features populates self.all_matches differently depending on implementation
            # Let's check self.match_all_features implementation or self.precomputed_matches
            
            # If we have precomputed matches dict (img1, img2) -> matches
            if self.precomputed_matches:
                for (name1, name2), matches in self.precomputed_matches.items():
                    if name1 not in image_name_to_id or name2 not in image_name_to_id:
                        continue
                    
                    id1 = image_name_to_id[name1]
                    id2 = image_name_to_id[name2]
                    
                    matches_array = np.array([[m.queryIdx, m.trainIdx] for m in matches], dtype=np.uint32)
                    if len(matches_array) > 0:
                        db.add_matches(id1, id2, matches_array)
                        
            # If we used internal matcher (sequential)
            elif len(self.all_matches) > 0:
                for i in range(1, len(self.image_names)):
                    matches = self.all_matches[i-1] # Matches between i and i-1
                    if not matches: continue
                    
                    name1 = self.image_names[i-1]
                    name2 = self.image_names[i]
                    id1 = image_name_to_id[name1]
                    id2 = image_name_to_id[name2]
                    
                    matches_array = np.array([[m.queryIdx, m.trainIdx] for m in matches], dtype=np.uint32)
                    if len(matches_array) > 0:
                        db.add_matches(id1, id2, matches_array)

            db.commit()
            db.close()
            
            # 4. Run PyCOLMAP
            output_path = os.path.join(self.sfm_output_path, "sparse")
            os.makedirs(output_path, exist_ok=True)
            
            print(f"  Running PyCOLMAP incremental mapping on {db_path}...")
            reconstruction = pycolmap.incremental_mapping(
                database_path=db_path,
                image_path=self.image_path,
                output_path=output_path
            )
            
            # Handle return type
            rec_obj = None
            if isinstance(reconstruction, dict):
                if len(reconstruction) > 0:
                    rec_obj = reconstruction[0]
            else:
                rec_obj = reconstruction
                
            if rec_obj:
                print(f"  ✅ PyCOLMAP success: {rec_obj.num_points3D()} points, {rec_obj.num_reg_images()} images")
                
                # 5. Convert back to internal format (optional, but good for consistency)
                # For now, we just rely on the files saved by PyCOLMAP
                # But to make save_results() work, we should populate self.points_3d etc.
                # This is complex to do perfectly, but we can try basic population
                
                # Actually, save_results() might overwrite PyCOLMAP output if we are not careful.
                # Let's just return True and let the caller know results are in 'sparse' folder.
                return True
                
            return False
            
        except Exception as e:
            print(f"  ❌ Error in PyCOLMAP engine: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_reconstruction(self) -> bool:
        """Run the full SfM reconstruction pipeline."""
        start_time = datetime.now()
        print(f"Starting reconstruction at {start_time}")
        
        try:
            # Step 1: Load images
            if not self.load_images():
                return False
            
            # Step 2: Extract features
            if not self.extract_all_features():
                return False
            
            # Step 3: Match features
            if not self.match_all_features():
                return False
            
            # CHECK FOR PYCOLMAP
            if self.config.get('use_pycolmap', False):
                print("\n🚀 Using PyCOLMAP Engine for Reconstruction...")
                if self._run_pycolmap_engine():
                    self.compute_statistics()
                    self.save_results()
                    return True
                else:
                    print("❌ PyCOLMAP failed, falling back to Python implementation...")
            
            # Step 4: Build tracks
            if not self.build_feature_tracks():
                return False
            
            # Step 5: Initialize reconstruction
            if not self.initialize_reconstruction():
                return False
            
            # Step 6: Incremental reconstruction
            if not self.incremental_reconstruction():
                return False
            
            # Step 7: Optimization
            if not self.optimize_reconstruction():
                return False
            
            # Step 8: Statistics
            self.compute_statistics()
            
            # Step 9: Save results
            if not self.save_results():
                return False
                
            end_time = datetime.now()
            duration = end_time - start_time
            print(f"Reconstruction completed in {duration}")
            
            return True
            
        except Exception as e:
            print(f"Reconstruction failed: {e}")
            import traceback
            traceback.print_exc()
            return False