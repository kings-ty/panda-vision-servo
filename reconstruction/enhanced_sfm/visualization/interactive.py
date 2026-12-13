"""
Interactive visualization tools for SfM reconstruction.
"""

import numpy as np
from typing import List, Dict, Optional, Callable

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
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
    
    def add_custom_callback(self, event_type: str, callback: Callable):
        """
        Add custom callback for specific events.
        
        Args:
            event_type: Type of event ('camera_changed', 'point_selected', etc.)
            callback: Callback function
        """
        # Implementation would depend on specific needs
        pass


class ComparisonViewer:
    """Side-by-side comparison viewer for multiple SfM reconstructions."""
    
    def __init__(self):
        """Initialize comparison viewer."""
        self.fig = None
        self.axes = None
        self.reconstructions = []
        self.labels = []
        
    def launch(self, reconstructions: List[Dict], labels: List[str]):
        """
        Launch comparison viewer.
        
        Args:
            reconstructions: List of reconstruction dictionaries
            labels: Labels for each reconstruction
        """
        self.reconstructions = reconstructions
        self.labels = labels
        
        num_recons = len(reconstructions)
        cols = min(3, num_recons)
        rows = (num_recons + cols - 1) // cols
        
        self.fig, self.axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows),
                                         subplot_kw={'projection': '3d'})
        
        if num_recons == 1:
            self.axes = [self.axes]
        elif rows == 1:
            self.axes = self.axes.flatten()
        else:
            self.axes = self.axes.flatten()
        
        for i, (recon, label) in enumerate(zip(reconstructions, labels)):
            if i < len(self.axes):
                self._plot_reconstruction(self.axes[i], recon, label)
        
        # Hide unused subplots
        for i in range(len(reconstructions), len(self.axes)):
            self.axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()
    
    def _plot_reconstruction(self, ax, reconstruction: Dict, label: str):
        """Plot a single reconstruction in the given axis."""
        points_3d = reconstruction.get('points_3d', np.array([]))
        camera_poses = reconstruction.get('camera_poses', [])
        
        if len(points_3d) > 0:
            colors = points_3d[:, 2]  # Color by Z
            ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2],
                      c=colors, s=1, alpha=0.6, cmap='viridis')
        
        if camera_poses:
            positions = np.array([pose[:3, 3] for pose in camera_poses])
            ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                      c='red', s=50, marker='^', alpha=0.8)
            
            if len(positions) > 1:
                ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                       'r--', linewidth=1, alpha=0.7)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'{label}\\n{len(points_3d)} points, {len(camera_poses)} cameras')
        
        # Set equal aspect ratio
        if len(points_3d) > 0:
            max_range = np.array([points_3d[:,0].max()-points_3d[:,0].min(),
                                 points_3d[:,1].max()-points_3d[:,1].min(),
                                 points_3d[:,2].max()-points_3d[:,2].min()]).max() / 2.0
            mid_x = (points_3d[:,0].max()+points_3d[:,0].min()) * 0.5
            mid_y = (points_3d[:,1].max()+points_3d[:,1].min()) * 0.5
            mid_z = (points_3d[:,2].max()+points_3d[:,2].min()) * 0.5
            
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)


class ProgressViewer:
    """Real-time progress viewer for SfM reconstruction."""
    
    def __init__(self):
        """Initialize progress viewer."""
        self.fig = None
        self.ax = None
        self.points_data = []
        self.camera_data = []
        
    def initialize(self):
        """Initialize the progress viewer window."""
        plt.ion()  # Enable interactive mode
        self.fig, self.ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': '3d'})
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_zlabel('Z (m)')
        self.ax.set_title('SfM Reconstruction Progress')
        
    def update(self, points_3d: np.ndarray = None, camera_pose: np.ndarray = None,
               status_text: str = ""):
        """
        Update the progress visualization.
        
        Args:
            points_3d: New 3D points to add
            camera_pose: New camera pose to add
            status_text: Status text to display
        """
        if not self.fig:
            return
            
        if points_3d is not None and len(points_3d) > 0:
            self.points_data.extend(points_3d.tolist())
            
        if camera_pose is not None:
            self.camera_data.append(camera_pose)
            
        # Clear and redraw
        self.ax.clear()
        
        # Plot accumulated points
        if self.points_data:
            points_array = np.array(self.points_data)
            colors = points_array[:, 2]  # Color by Z
            self.ax.scatter(points_array[:, 0], points_array[:, 1], points_array[:, 2],
                          c=colors, s=1, alpha=0.6, cmap='viridis')
        
        # Plot camera trajectory
        if self.camera_data:
            positions = np.array([pose[:3, 3] for pose in self.camera_data])
            self.ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                          c='red', s=50, marker='^', alpha=0.8)
            
            if len(positions) > 1:
                self.ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                           'r--', linewidth=2, alpha=0.7)
        
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_zlabel('Z (m)')
        
        title = f'SfM Progress: {len(self.points_data)} points, {len(self.camera_data)} cameras'
        if status_text:
            title += f'\\n{status_text}'
        self.ax.set_title(title)
        
        plt.draw()
        plt.pause(0.1)  # Small pause to allow GUI updates
        
    def finalize(self):
        """Finalize the progress viewer."""
        if self.fig:
            plt.ioff()  # Disable interactive mode
            plt.show()