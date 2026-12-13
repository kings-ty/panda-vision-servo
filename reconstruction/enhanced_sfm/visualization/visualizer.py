"""
Main visualization class for SfM reconstruction results.
"""

import os
import cv2
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any

import matplotlib
matplotlib.use('Agg')
try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Matplotlib import failed: {e}")
    MATPLOTLIB_AVAILABLE = False

from .plots import PlotGenerator


class SfMVisualizer:
    """Comprehensive visualization for SfM reconstruction results."""
    
    def __init__(self, output_path: str, config: Optional[Dict] = None):
        """
        Initialize SfM visualizer.
        
        Args:
            output_path: Directory to save visualization outputs
            config: Optional configuration dictionary
        """
        self.output_path = output_path
        self.plot_generator = PlotGenerator()
        
        # Default configuration
        self.config = {
            'figure_size': (15, 10),
            'dpi': 300,
            'point_size': 1,
            'camera_size': 100,
            'trajectory_width': 2,
            'colormap': 'viridis',
            'save_format': 'png'
        }
        
        if config:
            self.config.update(config)
        
        os.makedirs(output_path, exist_ok=True)
    
    def visualize_reconstruction(self, points_3d: np.ndarray, 
                               camera_poses: List[np.ndarray],
                               statistics: Dict[str, Any],
                               timestamp: str = None) -> Dict[str, str]:
        """
        Create comprehensive visualization of SfM reconstruction.
        
        Args:
            points_3d: 3D points array (N x 3)
            camera_poses: List of camera pose matrices
            statistics: Reconstruction statistics
            timestamp: Optional timestamp for filenames
            
        Returns:
            Dictionary mapping plot types to saved file paths
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        saved_files = {}
        
        if len(points_3d) == 0:
            print("Warning: No 3D points to visualize")
            return saved_files
        
        print("Creating comprehensive reconstruction visualization...")
        
        # 1. Main 3D reconstruction plot
        print("  Creating main 3D reconstruction plot...")
        main_file = self._create_main_3d_plot(points_3d, camera_poses, statistics, timestamp)
        saved_files['main_3d'] = main_file
        
        # 2. Detailed analysis plots
        print("  Creating detailed analysis plots...")
        analysis_file = self._create_analysis_plots(points_3d, camera_poses, statistics, timestamp)
        saved_files['analysis'] = analysis_file
        
        # 3. Camera trajectory visualization
        if len(camera_poses) > 1:
            print("  Creating camera trajectory plot...")
            trajectory_file = self._create_trajectory_plot(camera_poses, timestamp)
            saved_files['trajectory'] = trajectory_file
        
        # 4. Statistics dashboard
        print("  Creating statistics dashboard...")
        stats_file = self._create_statistics_dashboard(statistics, timestamp)
        saved_files['statistics'] = stats_file
        
        # 5. Point cloud projections
        print("  Creating point cloud projections...")
        projections_file = self._create_projection_plots(points_3d, timestamp)
        saved_files['projections'] = projections_file
        
        print(f"  All visualizations saved with timestamp: {timestamp}")
        return saved_files
    
    def _create_main_3d_plot(self, points_3d: np.ndarray, 
                           camera_poses: List[np.ndarray],
                           statistics: Dict[str, Any], 
                           timestamp: str) -> str:
        """Create main 3D reconstruction plot with multiple views."""
        fig = plt.figure(figsize=self.config['figure_size'])
        
        # Main 3D plot
        ax1 = fig.add_subplot(221, projection='3d')
        
        # Color points by depth (Z coordinate)
        if len(points_3d) > 0:
            colors = points_3d[:, 2]
            scatter = ax1.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2],
                                c=colors, s=self.config['point_size'], 
                                alpha=0.6, cmap=self.config['colormap'])
            plt.colorbar(scatter, ax=ax1, shrink=0.5, label='Depth (Z)')
        
        # Plot camera poses
        if camera_poses:
            positions = np.array([pose[:3, 3] for pose in camera_poses])
            
            # Camera positions
            ax1.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                       c='red', s=self.config['camera_size'], marker='^', 
                       label='Cameras', alpha=0.8)
            
            # Camera trajectory
            ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                    'r--', linewidth=self.config['trajectory_width'], 
                    alpha=0.7, label='Trajectory')
            
            # Camera orientation vectors
            for i, pose in enumerate(camera_poses[::max(1, len(camera_poses)//10)]):
                origin = pose[:3, 3]
                z_axis = pose[:3, 2] * 0.5  # Camera looking direction
                ax1.quiver(origin[0], origin[1], origin[2],
                          z_axis[0], z_axis[1], z_axis[2],
                          color='blue', alpha=0.8, arrow_length_ratio=0.1)
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title('Enhanced SfM 3D Reconstruction')
        ax1.legend()
        
        # Top view (XY projection)
        ax2 = fig.add_subplot(222)
        if len(points_3d) > 0:
            ax2.scatter(points_3d[:, 0], points_3d[:, 1], 
                       c=colors, s=self.config['point_size'], 
                       alpha=0.6, cmap=self.config['colormap'])
        if camera_poses:
            ax2.scatter(positions[:, 0], positions[:, 1], 
                       c='red', s=50, marker='^')
            ax2.plot(positions[:, 0], positions[:, 1], 'r--', alpha=0.7)
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title('Top View (XY Projection)')
        ax2.grid(True, alpha=0.3)
        ax2.axis('equal')
        
        # Side view (XZ projection)
        ax3 = fig.add_subplot(223)
        if len(points_3d) > 0:
            ax3.scatter(points_3d[:, 0], points_3d[:, 2], 
                       c=colors, s=self.config['point_size'], 
                       alpha=0.6, cmap=self.config['colormap'])
        if camera_poses:
            ax3.scatter(positions[:, 0], positions[:, 2], 
                       c='red', s=50, marker='^')
            ax3.plot(positions[:, 0], positions[:, 2], 'r--', alpha=0.7)
        ax3.set_xlabel('X (m)')
        ax3.set_ylabel('Z (m)')
        ax3.set_title('Side View (XZ Projection)')
        ax3.grid(True, alpha=0.3)
        
        # Statistics panel
        ax4 = fig.add_subplot(224)
        ax4.axis('off')
        stats_text = self._format_statistics_text(statistics)
        ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes, 
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        
        filename = os.path.join(self.output_path, f'main_reconstruction_{timestamp}.{self.config["save_format"]}')
        plt.savefig(filename, dpi=self.config['dpi'], bbox_inches='tight')
        plt.close()
        
        return filename
    
    def _create_analysis_plots(self, points_3d: np.ndarray,
                             camera_poses: List[np.ndarray], 
                             statistics: Dict[str, Any],
                             timestamp: str) -> str:
        """Create detailed analysis plots."""
        fig, axes = plt.subplots(2, 2, figsize=self.config['figure_size'])
        
        # Point distribution histograms
        if len(points_3d) > 0:
            axes[0, 0].hist([points_3d[:, 0], points_3d[:, 1], points_3d[:, 2]], 
                           bins=30, alpha=0.7, label=['X', 'Y', 'Z'], density=True)
            axes[0, 0].set_title('3D Point Coordinate Distribution')
            axes[0, 0].set_xlabel('Coordinate Value (m)')
            axes[0, 0].set_ylabel('Density')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # Distance distribution from centroid
        if len(points_3d) > 0:
            centroid = np.mean(points_3d, axis=0)
            distances = np.linalg.norm(points_3d - centroid, axis=1)
            axes[0, 1].hist(distances, bins=30, alpha=0.7, color='green', edgecolor='black')
            axes[0, 1].set_title('Distance from Centroid Distribution')
            axes[0, 1].set_xlabel('Distance (m)')
            axes[0, 1].set_ylabel('Count')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Feature statistics (if available)
        if 'mean_features_per_image' in statistics:
            feature_stats = [
                statistics.get('mean_features_per_image', 0),
                statistics.get('mean_matches_per_pair', 0),
                statistics.get('mean_track_length', 0)
            ]
            labels = ['Features/Image', 'Matches/Pair', 'Track Length']
            
            axes[1, 0].bar(labels, feature_stats, alpha=0.7, color=['blue', 'orange', 'green'])
            axes[1, 0].set_title('Feature Processing Statistics')
            axes[1, 0].set_ylabel('Average Count')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Rotate labels for better readability
            for label in axes[1, 0].get_xticklabels():
                label.set_rotation(45)
        
        # Quality metrics radar plot (simplified)
        if all(key in statistics for key in ['reconstruction_quality_score', 'point_density', 'multi_view_track_ratio']):
            quality_metrics = [
                statistics.get('reconstruction_quality_score', 0) / 100,
                min(1.0, statistics.get('point_density', 0) * 100),
                statistics.get('multi_view_track_ratio', 0),
                min(1.0, statistics.get('matching_efficiency', 0))
            ]
            metric_labels = ['Quality\\nScore', 'Point\\nDensity', 'Multi-view\\nTracks', 'Matching\\nEfficiency']
            
            angles = np.linspace(0, 2*np.pi, len(quality_metrics), endpoint=False)
            quality_metrics.append(quality_metrics[0])  # Close the plot
            angles = np.concatenate((angles, [angles[0]]))
            
            axes[1, 1] = plt.subplot(224, projection='polar')
            axes[1, 1].plot(angles, quality_metrics, 'o-', linewidth=2, color='red')
            axes[1, 1].fill(angles, quality_metrics, alpha=0.25, color='red')
            axes[1, 1].set_xticks(angles[:-1])
            axes[1, 1].set_xticklabels(metric_labels)
            axes[1, 1].set_ylim(0, 1)
            axes[1, 1].set_title('Quality Metrics', pad=20)
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        filename = os.path.join(self.output_path, f'detailed_analysis_{timestamp}.{self.config["save_format"]}')
        plt.savefig(filename, dpi=self.config['dpi'], bbox_inches='tight')
        plt.close()
        
        return filename
    
    def _create_trajectory_plot(self, camera_poses: List[np.ndarray], 
                              timestamp: str) -> str:
        """Create focused camera trajectory visualization."""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        positions = np.array([pose[:3, 3] for pose in camera_poses])
        
        # Plot trajectory with gradient colors
        for i in range(len(positions) - 1):
            color_intensity = i / max(1, len(positions) - 2)
            ax.plot(positions[i:i+2, 0], positions[i:i+2, 1], positions[i:i+2, 2],
                   color=plt.cm.plasma(color_intensity), 
                   linewidth=self.config['trajectory_width'], alpha=0.8)
        
        # Camera positions with labels
        for i, pos in enumerate(positions[::max(1, len(positions)//20)]):
            ax.scatter(*pos, s=self.config['camera_size'], c='red', marker='o')
            ax.text(pos[0], pos[1], pos[2], f'  C{i}', fontsize=8)
        
        # Camera orientation arrows
        for i, pose in enumerate(camera_poses[::max(1, len(camera_poses)//10)]):
            origin = pose[:3, 3]
            forward = -pose[:3, 2] * 0.3  # Camera forward direction
            ax.quiver(origin[0], origin[1], origin[2],
                     forward[0], forward[1], forward[2],
                     color='blue', alpha=0.7, arrow_length_ratio=0.1)
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Camera Trajectory with Orientations')
        
        # Add trajectory statistics
        if len(positions) > 1:
            trajectory_length = sum(np.linalg.norm(positions[i+1] - positions[i]) 
                                  for i in range(len(positions)-1))
            ax.text2D(0.02, 0.98, f'Trajectory Length: {trajectory_length:.2f}m\\nNum Cameras: {len(camera_poses)}',
                     transform=ax.transAxes, fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        filename = os.path.join(self.output_path, f'camera_trajectory_{timestamp}.{self.config["save_format"]}')
        plt.savefig(filename, dpi=self.config['dpi'], bbox_inches='tight')
        plt.close()
        
        return filename
    
    def _create_statistics_dashboard(self, statistics: Dict[str, Any], 
                                   timestamp: str) -> str:
        """Create comprehensive statistics dashboard."""
        fig = plt.figure(figsize=(16, 12))
        
        # Create grid for subplots
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Basic counts (top-left)
        ax1 = fig.add_subplot(gs[0, 0])
        basic_counts = [
            statistics.get('num_points', 0),
            statistics.get('num_cameras', 0), 
            statistics.get('num_tracks', 0),
            statistics.get('total_features_detected', 0)
        ]
        labels = ['3D Points', 'Cameras', 'Tracks', 'Features']
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'orange']
        
        bars = ax1.bar(labels, basic_counts, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_title('Reconstruction Counts')
        ax1.set_ylabel('Count')
        
        # Add value labels on bars
        for bar, count in zip(bars, basic_counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}', ha='center', va='bottom')
        
        # 2. Quality scores (top-center)
        ax2 = fig.add_subplot(gs[0, 1])
        quality_scores = [
            statistics.get('reconstruction_quality_score', 0),
            statistics.get('multi_view_track_ratio', 0) * 100,
            statistics.get('matching_efficiency', 0) * 100
        ]
        quality_labels = ['Overall\\nQuality', 'Multi-view\\nTracks (%)', 'Matching\\nEfficiency (%)']
        
        bars2 = ax2.bar(quality_labels, quality_scores, color='lightblue', alpha=0.7, edgecolor='black')
        ax2.set_title('Quality Metrics')
        ax2.set_ylabel('Score')
        ax2.set_ylim(0, 100)
        
        # Add value labels
        for bar, score in zip(bars2, quality_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{score:.1f}', ha='center', va='bottom')
        
        # 3. Spatial statistics (top-right)
        ax3 = fig.add_subplot(gs[0, 2])
        if 'bbox_size' in statistics:
            bbox_size = statistics['bbox_size']
            spatial_labels = ['X Range', 'Y Range', 'Z Range']
            ax3.bar(spatial_labels, bbox_size, color='lightgreen', alpha=0.7, edgecolor='black')
            ax3.set_title('Scene Dimensions (m)')
            ax3.set_ylabel('Size (m)')
            
            # Add value labels
            for i, (label, size) in enumerate(zip(spatial_labels, bbox_size)):
                ax3.text(i, size, f'{size:.2f}', ha='center', va='bottom')
        
        # 4. Feature distribution (middle-left)
        ax4 = fig.add_subplot(gs[1, 0])
        if 'track_length_histogram' in statistics:
            hist_data = statistics['track_length_histogram']
            lengths = list(hist_data.keys())
            counts = list(hist_data.values())
            
            ax4.bar(lengths, counts, alpha=0.7, color='purple', edgecolor='black')
            ax4.set_title('Track Length Distribution')
            ax4.set_xlabel('Track Length')
            ax4.set_ylabel('Count')
        
        # 5. Camera statistics (middle-center)
        ax5 = fig.add_subplot(gs[1, 1])
        if 'baselines' in statistics and statistics['baselines']:
            baselines = statistics['baselines']
            ax5.hist(baselines, bins=min(20, len(baselines)), alpha=0.7, 
                    color='orange', edgecolor='black')
            ax5.set_title('Camera Baseline Distribution')
            ax5.set_xlabel('Baseline Distance (m)')
            ax5.set_ylabel('Frequency')
            ax5.axvline(np.mean(baselines), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(baselines):.3f}m')
            ax5.legend()
        
        # 6. Point density visualization (middle-right)
        ax6 = fig.add_subplot(gs[1, 2])
        density_metrics = [
            statistics.get('point_density', 0),
            statistics.get('points_per_camera', 0) / 1000,  # Scale for visualization
            statistics.get('trajectory_length', 0) / 10     # Scale for visualization
        ]
        density_labels = ['Point\\nDensity', 'Points/Camera\\n(x1000)', 'Trajectory\\n(x10m)']
        
        bars6 = ax6.bar(density_labels, density_metrics, color='cyan', alpha=0.7, edgecolor='black')
        ax6.set_title('Density Metrics')
        ax6.set_ylabel('Scaled Values')
        
        # 7. Processing summary (bottom row, spans all columns)
        ax7 = fig.add_subplot(gs[2, :])
        ax7.axis('off')
        
        # Create detailed text summary
        summary_text = self._create_detailed_summary(statistics)
        ax7.text(0.5, 0.5, summary_text, transform=ax7.transAxes,
                fontsize=10, ha='center', va='center', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.suptitle('Enhanced SfM Reconstruction Dashboard', fontsize=16, fontweight='bold')
        
        filename = os.path.join(self.output_path, f'statistics_dashboard_{timestamp}.{self.config["save_format"]}')
        plt.savefig(filename, dpi=self.config['dpi'], bbox_inches='tight')
        plt.close()
        
        return filename
    
    def _create_projection_plots(self, points_3d: np.ndarray, timestamp: str) -> str:
        """Create 2D projections of the 3D point cloud."""
        fig, axes = plt.subplots(2, 2, figsize=self.config['figure_size'])
        
        if len(points_3d) > 0:
            # Color by Z coordinate
            colors = points_3d[:, 2]
            
            # XY projection
            scatter1 = axes[0, 0].scatter(points_3d[:, 0], points_3d[:, 1], 
                                        c=colors, s=self.config['point_size'], 
                                        alpha=0.6, cmap=self.config['colormap'])
            axes[0, 0].set_xlabel('X (m)')
            axes[0, 0].set_ylabel('Y (m)')
            axes[0, 0].set_title('XY Projection (colored by Z)')
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].axis('equal')
            plt.colorbar(scatter1, ax=axes[0, 0])
            
            # XZ projection  
            scatter2 = axes[0, 1].scatter(points_3d[:, 0], points_3d[:, 2], 
                                        c=points_3d[:, 1], s=self.config['point_size'], 
                                        alpha=0.6, cmap=self.config['colormap'])
            axes[0, 1].set_xlabel('X (m)')
            axes[0, 1].set_ylabel('Z (m)')
            axes[0, 1].set_title('XZ Projection (colored by Y)')
            axes[0, 1].grid(True, alpha=0.3)
            plt.colorbar(scatter2, ax=axes[0, 1])
            
            # YZ projection
            scatter3 = axes[1, 0].scatter(points_3d[:, 1], points_3d[:, 2], 
                                        c=points_3d[:, 0], s=self.config['point_size'], 
                                        alpha=0.6, cmap=self.config['colormap'])
            axes[1, 0].set_xlabel('Y (m)')
            axes[1, 0].set_ylabel('Z (m)')
            axes[1, 0].set_title('YZ Projection (colored by X)')
            axes[1, 0].grid(True, alpha=0.3)
            plt.colorbar(scatter3, ax=axes[1, 0])
            
            # Density plot (2D histogram)
            axes[1, 1].hist2d(points_3d[:, 0], points_3d[:, 1], bins=50, 
                             cmap=self.config['colormap'])
            axes[1, 1].set_xlabel('X (m)')
            axes[1, 1].set_ylabel('Y (m)')
            axes[1, 1].set_title('Point Density (XY)')
            
        plt.tight_layout()
        
        filename = os.path.join(self.output_path, f'point_projections_{timestamp}.{self.config["save_format"]}')
        plt.savefig(filename, dpi=self.config['dpi'], bbox_inches='tight')
        plt.close()
        
        return filename
    
    def _format_statistics_text(self, statistics: Dict[str, Any]) -> str:
        """Format statistics for text display."""
        text = f"""RECONSTRUCTION STATISTICS:

• Images: {statistics.get('num_cameras', 0)}
• 3D Points: {statistics.get('num_points', 0)}
• Feature Tracks: {statistics.get('num_tracks', 0)}

• Quality Score: {statistics.get('reconstruction_quality_score', 0):.1f}/100
• Point Density: {statistics.get('point_density', 0):.3f} pts/m³
• Trajectory Length: {statistics.get('trajectory_length', 0):.2f}m

• Avg Features/Image: {statistics.get('mean_features_per_image', 0):.1f}
• Avg Track Length: {statistics.get('mean_track_length', 0):.1f}
• Multi-view Tracks: {statistics.get('multi_view_track_ratio', 0)*100:.1f}%"""
        
        return text
    
    def _create_detailed_summary(self, statistics: Dict[str, Any]) -> str:
        """Create detailed summary text."""
        summary = f"""ENHANCED SfM RECONSTRUCTION SUMMARY

BASIC METRICS:
  • Total Images Processed: {statistics.get('num_cameras', 0)}
  • 3D Points Reconstructed: {statistics.get('num_points', 0):,}
  • Feature Tracks Built: {statistics.get('num_tracks', 0):,}
  • Total Features Detected: {statistics.get('total_features_detected', 0):,}

QUALITY ASSESSMENT:
  • Overall Quality Score: {statistics.get('reconstruction_quality_score', 0):.1f}/100
  • Multi-view Track Ratio: {statistics.get('multi_view_track_ratio', 0)*100:.1f}%
  • Feature Matching Efficiency: {statistics.get('matching_efficiency', 0)*100:.1f}%
  • Point Cloud Density: {statistics.get('point_density', 0):.6f} points/m³

GEOMETRIC PROPERTIES:"""
        
        if 'bbox_size' in statistics:
            bbox = statistics['bbox_size']
            summary += f"""
  • Scene Dimensions: {bbox[0]:.2f} × {bbox[1]:.2f} × {bbox[2]:.2f} meters
  • Estimated Scene Scale: {statistics.get('estimated_scene_scale', 0):.2f} meters
  • Camera Trajectory Length: {statistics.get('trajectory_length', 0):.2f} meters"""
            
        summary += f"""

PROCESSING STATISTICS:
  • Average Features per Image: {statistics.get('mean_features_per_image', 0):.1f}
  • Average Matches per Image Pair: {statistics.get('mean_matches_per_pair', 0):.1f}
  • Average Track Length: {statistics.get('mean_track_length', 0):.1f} images
  • Points per Camera: {statistics.get('points_per_camera', 0):.1f}"""
        
        return summary
    
    def create_comparison_plot(self, sfm_results: List[Dict[str, Any]], 
                             labels: List[str], timestamp: str = None) -> str:
        """
        Create comparison plot between different SfM results.
        
        Args:
            sfm_results: List of SfM result dictionaries
            labels: Labels for each result
            timestamp: Optional timestamp for filename
            
        Returns:
            Path to saved comparison plot
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        fig, axes = plt.subplots(2, 2, figsize=self.config['figure_size'])
        
        # Extract metrics for comparison
        metrics = ['num_points', 'reconstruction_quality_score', 'point_density', 'trajectory_length']
        metric_labels = ['3D Points', 'Quality Score', 'Point Density', 'Trajectory Length']
        
        for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
            row, col = i // 2, i % 2
            
            values = [result['statistics'].get(metric, 0) for result in sfm_results]
            
            bars = axes[row, col].bar(labels, values, alpha=0.7)
            axes[row, col].set_title(f'{label} Comparison')
            axes[row, col].set_ylabel(label)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[row, col].text(bar.get_x() + bar.get_width()/2., height,
                                  f'{value:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.suptitle('SfM Algorithm Comparison', fontsize=16, fontweight='bold', y=1.02)
        
        filename = os.path.join(self.output_path, f'sfm_comparison_{timestamp}.{self.config["save_format"]}')
        plt.savefig(filename, dpi=self.config['dpi'], bbox_inches='tight')
        plt.close()
        
        return filename