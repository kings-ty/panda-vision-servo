"""
Statistics computation for SfM reconstruction quality assessment.
"""

import numpy as np
from typing import List, Dict, Any, Optional
from collections import defaultdict


class ReconstructionStats:
    """Compute comprehensive statistics for SfM reconstruction quality."""
    
    def __init__(self):
        """Initialize statistics calculator."""
        self.stats = {}
        
    def compute_statistics(self, points_3d: List[List[float]], 
                         camera_poses: List[np.ndarray],
                         tracks: Dict[int, List],
                         all_keypoints: List[List],
                         all_matches: List[List]) -> Dict[str, Any]:
        """
        Compute comprehensive reconstruction statistics.
        
        Args:
            points_3d: List of 3D points
            camera_poses: List of camera pose matrices
            tracks: Feature tracks dictionary
            all_keypoints: Keypoints for all images
            all_matches: Matches between consecutive images
            
        Returns:
            Dictionary containing statistics
        """
        self.stats = {}
        
        if len(points_3d) > 0:
            self._compute_point_cloud_stats(points_3d)
            
        if len(camera_poses) > 0:
            self._compute_camera_stats(camera_poses)
            
        if tracks:
            self._compute_track_stats(tracks)
            
        if all_keypoints:
            self._compute_feature_stats(all_keypoints, all_matches)
            
        self._compute_quality_metrics(points_3d, camera_poses)
        
        return self.stats
    
    def _compute_point_cloud_stats(self, points_3d: List[List[float]]):
        """Compute point cloud statistics."""
        points_array = np.array(points_3d)
        
        # Bounding box
        bbox_min = np.min(points_array, axis=0)
        bbox_max = np.max(points_array, axis=0)
        bbox_size = bbox_max - bbox_min
        bbox_center = (bbox_min + bbox_max) / 2
        
        # Point distribution
        centroid = np.mean(points_array, axis=0)
        distances_from_centroid = np.linalg.norm(points_array - centroid, axis=1)
        
        # Point density (points per unit volume)
        volume = np.prod(bbox_size)
        density = len(points_3d) / max(volume, 1e-8)
        
        # Point statistics
        self.stats.update({
            'num_points': len(points_3d),
            'bbox_min': bbox_min.tolist(),
            'bbox_max': bbox_max.tolist(), 
            'bbox_size': bbox_size.tolist(),
            'bbox_center': bbox_center.tolist(),
            'bbox_volume': volume,
            'point_density': density,
            'centroid': centroid.tolist(),
            'mean_distance_from_centroid': np.mean(distances_from_centroid),
            'std_distance_from_centroid': np.std(distances_from_centroid),
            'median_distance_from_centroid': np.median(distances_from_centroid)
        })
        
        # Point distribution by axis
        for i, axis in enumerate(['x', 'y', 'z']):
            coords = points_array[:, i]
            self.stats[f'{axis}_mean'] = np.mean(coords)
            self.stats[f'{axis}_std'] = np.std(coords)
            self.stats[f'{axis}_range'] = np.max(coords) - np.min(coords)
    
    def _compute_camera_stats(self, camera_poses: List[np.ndarray]):
        """Compute camera trajectory statistics."""
        positions = np.array([pose[:3, 3] for pose in camera_poses])
        
        # Trajectory length
        trajectory_length = 0.0
        if len(positions) > 1:
            for i in range(1, len(positions)):
                trajectory_length += np.linalg.norm(positions[i] - positions[i-1])
        
        # Camera spread
        camera_centroid = np.mean(positions, axis=0)
        camera_distances = np.linalg.norm(positions - camera_centroid, axis=0)
        
        # Baseline statistics (distances between consecutive cameras)
        baselines = []
        if len(positions) > 1:
            for i in range(1, len(positions)):
                baseline = np.linalg.norm(positions[i] - positions[i-1])
                baselines.append(baseline)
        
        self.stats.update({
            'num_cameras': len(camera_poses),
            'trajectory_length': trajectory_length,
            'camera_centroid': camera_centroid.tolist(),
            'mean_camera_distance_from_center': np.mean(camera_distances),
            'std_camera_distance_from_center': np.std(camera_distances),
            'baselines': baselines,
            'mean_baseline': np.mean(baselines) if baselines else 0.0,
            'std_baseline': np.std(baselines) if baselines else 0.0,
            'min_baseline': np.min(baselines) if baselines else 0.0,
            'max_baseline': np.max(baselines) if baselines else 0.0
        })
        
        # Camera orientation analysis
        self._analyze_camera_orientations(camera_poses)
    
    def _analyze_camera_orientations(self, camera_poses: List[np.ndarray]):
        """Analyze camera orientations and viewing directions."""
        viewing_dirs = []
        up_vectors = []
        
        for pose in camera_poses:
            R = pose[:3, :3]
            # Camera looks down -Z axis, up is +Y axis in camera coordinates
            viewing_dir = -R[:, 2]  # -Z axis in world coordinates
            up_vector = R[:, 1]     # +Y axis in world coordinates
            
            viewing_dirs.append(viewing_dir)
            up_vectors.append(up_vector)
        
        viewing_dirs = np.array(viewing_dirs)
        up_vectors = np.array(up_vectors)
        
        # Compute angular spread of viewing directions
        if len(viewing_dirs) > 1:
            angles_between_views = []
            for i in range(len(viewing_dirs)):
                for j in range(i+1, len(viewing_dirs)):
                    cos_angle = np.clip(np.dot(viewing_dirs[i], viewing_dirs[j]), -1, 1)
                    angle = np.arccos(cos_angle) * 180 / np.pi
                    angles_between_views.append(angle)
            
            self.stats.update({
                'viewing_angles_mean': np.mean(angles_between_views),
                'viewing_angles_std': np.std(angles_between_views),
                'viewing_angles_max': np.max(angles_between_views),
                'viewing_angles_min': np.min(angles_between_views)
            })
    
    def _compute_track_stats(self, tracks: Dict[int, List]):
        """Compute feature track statistics."""
        track_lengths = [len(track) for track in tracks.values()]
        
        # Track length distribution
        length_hist = defaultdict(int)
        for length in track_lengths:
            length_hist[length] += 1
        
        # Compute observation statistics
        total_observations = sum(track_lengths)
        
        self.stats.update({
            'num_tracks': len(tracks),
            'total_track_observations': total_observations,
            'mean_track_length': np.mean(track_lengths),
            'std_track_length': np.std(track_lengths),
            'median_track_length': np.median(track_lengths),
            'min_track_length': np.min(track_lengths) if track_lengths else 0,
            'max_track_length': np.max(track_lengths) if track_lengths else 0,
            'track_length_histogram': dict(length_hist)
        })
        
        # Multi-view tracking efficiency
        long_tracks = [t for t in track_lengths if t >= 3]
        if track_lengths:
            self.stats['multi_view_track_ratio'] = len(long_tracks) / len(track_lengths)
        else:
            self.stats['multi_view_track_ratio'] = 0.0
    
    def _compute_feature_stats(self, all_keypoints: List[List], 
                             all_matches: List[List]):
        """Compute feature detection and matching statistics."""
        # Feature detection stats
        feature_counts = [len(kp) if kp else 0 for kp in all_keypoints]
        match_counts = [len(matches) for matches in all_matches]
        
        self.stats.update({
            'total_features_detected': sum(feature_counts),
            'mean_features_per_image': np.mean(feature_counts),
            'std_features_per_image': np.std(feature_counts),
            'min_features_per_image': np.min(feature_counts) if feature_counts else 0,
            'max_features_per_image': np.max(feature_counts) if feature_counts else 0,
            'total_matches': sum(match_counts),
            'mean_matches_per_pair': np.mean(match_counts) if match_counts else 0,
            'std_matches_per_pair': np.std(match_counts) if match_counts else 0
        })
        
        # Matching efficiency
        if feature_counts and match_counts:
            # Estimate matching ratio (simplified)
            avg_features = np.mean(feature_counts)
            avg_matches = np.mean(match_counts)
            if avg_features > 0:
                self.stats['matching_efficiency'] = avg_matches / avg_features
            else:
                self.stats['matching_efficiency'] = 0.0
    
    def _compute_quality_metrics(self, points_3d: List[List[float]], 
                               camera_poses: List[np.ndarray]):
        """Compute overall reconstruction quality metrics."""
        # Completeness: ratio of successfully reconstructed views
        total_possible_pairs = len(camera_poses) * (len(camera_poses) - 1) // 2
        actual_pairs = len(camera_poses) - 1  # consecutive pairs
        
        if total_possible_pairs > 0:
            completeness = actual_pairs / total_possible_pairs
        else:
            completeness = 0.0
        
        # Reconstruction density
        if camera_poses and points_3d:
            points_per_camera = len(points_3d) / len(camera_poses)
        else:
            points_per_camera = 0.0
        
        # Scale estimation (average distance between cameras)
        if len(camera_poses) > 1:
            positions = np.array([pose[:3, 3] for pose in camera_poses])
            distances = []
            for i in range(len(positions)):
                for j in range(i+1, len(positions)):
                    distances.append(np.linalg.norm(positions[i] - positions[j]))
            scene_scale = np.median(distances) if distances else 0.0
        else:
            scene_scale = 0.0
        
        self.stats.update({
            'reconstruction_completeness': completeness,
            'points_per_camera': points_per_camera,
            'estimated_scene_scale': scene_scale,
            'reconstruction_quality_score': self._compute_quality_score()
        })
    
    def _compute_quality_score(self) -> float:
        """Compute a single quality score (0-100) for the reconstruction."""
        score = 0.0
        max_score = 100.0
        
        # Points density score (0-25 points)
        if 'point_density' in self.stats:
            density = self.stats['point_density']
            density_score = min(25.0, density * 1000)  # Scale appropriately
            score += density_score
        
        # Track quality score (0-25 points)
        if 'multi_view_track_ratio' in self.stats:
            track_score = self.stats['multi_view_track_ratio'] * 25.0
            score += track_score
        
        # Camera coverage score (0-25 points)
        if 'reconstruction_completeness' in self.stats:
            coverage_score = self.stats['reconstruction_completeness'] * 25.0
            score += coverage_score
        
        # Feature matching score (0-25 points)
        if 'matching_efficiency' in self.stats:
            matching_score = min(25.0, self.stats['matching_efficiency'] * 50.0)
            score += matching_score
        
        return min(score, max_score)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get all computed statistics."""
        return self.stats
    
    def print_summary(self):
        """Print a summary of key statistics."""
        print("\\n" + "="*50)
        print("RECONSTRUCTION STATISTICS SUMMARY")
        print("="*50)
        
        # Basic counts
        print(f"Images processed: {self.stats.get('num_cameras', 0)}")
        print(f"3D points: {self.stats.get('num_points', 0)}")
        print(f"Feature tracks: {self.stats.get('num_tracks', 0)}")
        print(f"Total features: {self.stats.get('total_features_detected', 0)}")
        
        # Quality metrics
        print("\\nQuality Metrics:")
        print(f"  Overall quality score: {self.stats.get('reconstruction_quality_score', 0):.1f}/100")
        print(f"  Point density: {self.stats.get('point_density', 0):.3f} pts/m³")
        print(f"  Multi-view track ratio: {self.stats.get('multi_view_track_ratio', 0)*100:.1f}%")
        print(f"  Matching efficiency: {self.stats.get('matching_efficiency', 0)*100:.1f}%")
        
        # Geometric properties
        if 'bbox_size' in self.stats:
            bbox = self.stats['bbox_size']
            print(f"\\nScene Dimensions:")
            print(f"  Bounding box: {bbox[0]:.2f} x {bbox[1]:.2f} x {bbox[2]:.2f} m")
            print(f"  Scene scale: {self.stats.get('estimated_scene_scale', 0):.2f} m")
            print(f"  Trajectory length: {self.stats.get('trajectory_length', 0):.2f} m")
        
        # Feature statistics
        print(f"\\nFeature Statistics:")
        print(f"  Avg features/image: {self.stats.get('mean_features_per_image', 0):.1f}")
        print(f"  Avg matches/pair: {self.stats.get('mean_matches_per_pair', 0):.1f}")
        print(f"  Avg track length: {self.stats.get('mean_track_length', 0):.1f}")
        
        print("="*50)
    
    def export_detailed_report(self, filename: str):
        """Export detailed statistics report to file."""
        import json
        
        with open(filename, 'w') as f:
            json.dump(self.stats, f, indent=2)
        
        # Also create human-readable report
        txt_filename = filename.replace('.json', '.txt')
        with open(txt_filename, 'w') as f:
            f.write("DETAILED RECONSTRUCTION STATISTICS REPORT\\n")
            f.write("=" * 60 + "\\n\\n")
            
            for category, data in self._organize_stats_by_category().items():
                f.write(f"{category.upper()}:\\n")
                f.write("-" * 30 + "\\n")
                
                for key, value in data.items():
                    if isinstance(value, float):
                        f.write(f"{key}: {value:.6f}\\n")
                    elif isinstance(value, list) and len(value) <= 10:
                        f.write(f"{key}: {value}\\n")
                    else:
                        f.write(f"{key}: {value}\\n")
                
                f.write("\\n")
    
    def _organize_stats_by_category(self) -> Dict[str, Dict[str, Any]]:
        """Organize statistics by category for reporting."""
        categories = {
            'Basic Counts': {},
            'Point Cloud Statistics': {},
            'Camera Statistics': {},
            'Track Statistics': {},
            'Feature Statistics': {},
            'Quality Metrics': {}
        }
        
        for key, value in self.stats.items():
            if 'num_' in key:
                categories['Basic Counts'][key] = value
            elif any(x in key for x in ['bbox', 'centroid', 'point', 'density']):
                categories['Point Cloud Statistics'][key] = value
            elif any(x in key for x in ['camera', 'trajectory', 'baseline', 'viewing']):
                categories['Camera Statistics'][key] = value
            elif 'track' in key:
                categories['Track Statistics'][key] = value
            elif any(x in key for x in ['feature', 'match']):
                categories['Feature Statistics'][key] = value
            elif any(x in key for x in ['quality', 'completeness', 'efficiency', 'score']):
                categories['Quality Metrics'][key] = value
            else:
                categories['Quality Metrics'][key] = value
        
        return categories