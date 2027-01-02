"""
Interactive visualization tools for SfM reconstruction.
"""

import numpy as np
from typing import List, Dict, Optional

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers the 3d projection (matplotlib < 3.2)
    import matplotlib.widgets as widgets
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class InteractiveViewer:
    """Interactive 3D viewer for SfM reconstruction results."""
    
    def __init__(self):
        """Initialize interactive viewer."""
        self.fig = None
        self.ax = None
        self.points_3d = None
        self.camera_poses = None
        self.current_view = 0
        self.show_cameras = True
        self.show_trajectory = True
        self.point_size = 1
        self.camera_size = 100
        
    def launch(self, points_3d: np.ndarray, camera_poses: List[np.ndarray],
               statistics: Optional[Dict] = None):
        """
        Launch interactive viewer.
        
        Args:
            points_3d: 3D points array
            camera_poses: List of camera pose matrices
            statistics: Optional reconstruction statistics
        """
        self.points_3d = points_3d
        self.camera_poses = camera_poses
        
        # Create figure and 3D axis
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Initial plot
        self._update_plot()
        
        # Add interactive controls
        self._add_controls()
        
        # Set up callbacks
        self._setup_callbacks()
        
        plt.show()
    
    def _update_plot(self):
        """Update the 3D plot based on current settings."""
        self.ax.clear()
        
        if self.points_3d is not None and len(self.points_3d) > 0:
            # Color points by depth (Z coordinate)
            colors = self.points_3d[:, 2]
            scatter = self.ax.scatter(self.points_3d[:, 0], self.points_3d[:, 1], 
                                    self.points_3d[:, 2], c=colors, s=self.point_size,
                                    alpha=0.6, cmap='viridis')
        
        if self.camera_poses and self.show_cameras:
            positions = np.array([pose[:3, 3] for pose in self.camera_poses])
            
            # Show camera positions
            self.ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                          c='red', s=self.camera_size, marker='^', alpha=0.8)
            
            # Show trajectory
            if self.show_trajectory and len(positions) > 1:
                self.ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                           'r--', linewidth=2, alpha=0.7)
            
            # Highlight current camera view
            if 0 <= self.current_view < len(positions):
                current_pos = positions[self.current_view]
                self.ax.scatter(*current_pos, c='yellow', s=self.camera_size*2, 
                              marker='*', alpha=1.0, edgecolors='black', linewidth=2)
                
                # Show camera orientation
                if self.current_view < len(self.camera_poses):
                    pose = self.camera_poses[self.current_view]
                    origin = pose[:3, 3]
                    forward = -pose[:3, 2] * 1.0  # Camera forward direction
                    self.ax.quiver(origin[0], origin[1], origin[2],
                                 forward[0], forward[1], forward[2],
                                 color='blue', alpha=1.0, arrow_length_ratio=0.1)
        
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_zlabel('Z (m)')
        self.ax.set_title(f'Interactive SfM Viewer - Camera {self.current_view + 1}/{len(self.camera_poses) if self.camera_poses else 0}')
        
        self.fig.canvas.draw()
    
    def _add_controls(self):
        """Add interactive control widgets."""
        # Make room for controls
        plt.subplots_adjust(bottom=0.25)
        
        # Camera view slider
        if self.camera_poses:
            ax_camera = plt.axes([0.1, 0.15, 0.3, 0.03])
            self.slider_camera = widgets.Slider(ax_camera, 'Camera View', 0, 
                                               len(self.camera_poses) - 1, 
                                               valinit=0, valfmt='%d')
            self.slider_camera.on_changed(self._on_camera_changed)
        
        # Point size slider
        ax_points = plt.axes([0.1, 0.10, 0.3, 0.03])
        self.slider_points = widgets.Slider(ax_points, 'Point Size', 0.1, 10, 
                                          valinit=self.point_size, valfmt='%.1f')
        self.slider_points.on_changed(self._on_point_size_changed)
        
        # Camera size slider
        ax_cam_size = plt.axes([0.1, 0.05, 0.3, 0.03])
        self.slider_cam_size = widgets.Slider(ax_cam_size, 'Camera Size', 10, 500,
                                            valinit=self.camera_size, valfmt='%d')
        self.slider_cam_size.on_changed(self._on_camera_size_changed)
        
        # Toggle buttons
        ax_cameras = plt.axes([0.5, 0.15, 0.1, 0.04])
        self.button_cameras = widgets.Button(ax_cameras, 'Toggle Cameras')
        self.button_cameras.on_clicked(self._on_toggle_cameras)
        
        ax_trajectory = plt.axes([0.65, 0.15, 0.1, 0.04])
        self.button_trajectory = widgets.Button(ax_trajectory, 'Toggle Trajectory')
        self.button_trajectory.on_clicked(self._on_toggle_trajectory)
        
        # Reset view button
        ax_reset = plt.axes([0.8, 0.15, 0.1, 0.04])
        self.button_reset = widgets.Button(ax_reset, 'Reset View')
        self.button_reset.on_clicked(self._on_reset_view)
        
        # View presets
        ax_top = plt.axes([0.5, 0.10, 0.08, 0.03])
        self.button_top = widgets.Button(ax_top, 'Top View')
        self.button_top.on_clicked(lambda x: self._set_view(0, -90))
        
        ax_side = plt.axes([0.59, 0.10, 0.08, 0.03])
        self.button_side = widgets.Button(ax_side, 'Side View')
        self.button_side.on_clicked(lambda x: self._set_view(0, 0))
        
        ax_front = plt.axes([0.68, 0.10, 0.08, 0.03])
        self.button_front = widgets.Button(ax_front, 'Front View')
        self.button_front.on_clicked(lambda x: self._set_view(90, 0))
        
        ax_iso = plt.axes([0.77, 0.10, 0.08, 0.03])
        self.button_iso = widgets.Button(ax_iso, 'Isometric')
        self.button_iso.on_clicked(lambda x: self._set_view(45, -30))
    
    def _setup_callbacks(self):
        """Set up additional callbacks for mouse interactions."""
        self.fig.canvas.mpl_connect('button_press_event', self._on_mouse_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
    
    def _on_camera_changed(self, val):
        """Callback for camera view slider."""
        self.current_view = int(self.slider_camera.val)
        self._update_plot()
    
    def _on_point_size_changed(self, val):
        """Callback for point size slider."""
        self.point_size = self.slider_points.val
        self._update_plot()
    
    def _on_camera_size_changed(self, val):
        """Callback for camera size slider."""
        self.camera_size = int(self.slider_cam_size.val)
        self._update_plot()
    
    def _on_toggle_cameras(self, event):
        """Callback for toggle cameras button."""
        self.show_cameras = not self.show_cameras
        self._update_plot()
    
    def _on_toggle_trajectory(self, event):
        """Callback for toggle trajectory button."""
        self.show_trajectory = not self.show_trajectory
        self._update_plot()
    
    def _on_reset_view(self, event):
        """Callback for reset view button."""
        self.ax.view_init(elev=20, azim=-60)
        self.fig.canvas.draw()
    
    def _set_view(self, azim, elev):
        """Set specific view angle."""
        self.ax.view_init(elev=elev, azim=azim)
        self.fig.canvas.draw()
    
    def _on_mouse_click(self, event):
        """Handle mouse clicks for point selection."""
        if event.inaxes == self.ax and event.button == 1:  # Left click
            # Get 3D coordinates of click (simplified)
            # In a full implementation, this would involve ray-casting
            pass
    
    def _on_key_press(self, event):
        """Handle keyboard shortcuts."""
        if event.key == 'left' and self.camera_poses:
            self.current_view = max(0, self.current_view - 1)
            if hasattr(self, 'slider_camera'):
                self.slider_camera.set_val(self.current_view)
        elif event.key == 'right' and self.camera_poses:
            self.current_view = min(len(self.camera_poses) - 1, self.current_view + 1)
            if hasattr(self, 'slider_camera'):
                self.slider_camera.set_val(self.current_view)
        elif event.key == 'c':
            self._on_toggle_cameras(None)
        elif event.key == 't':
            self._on_toggle_trajectory(None)
        elif event.key == 'r':
            self._on_reset_view(None)
    
