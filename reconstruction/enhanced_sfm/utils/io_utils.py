"""
Input/Output utilities for SfM data.
"""

import os
import numpy as np
import json
import pickle
from typing import Dict, List, Tuple, Any


def save_ply_file(points_3d: np.ndarray, filename: str, colors: np.ndarray = None):
    """
    Save 3D points as PLY file.
    
    Args:
        points_3d: 3D points array (N x 3)
        filename: Output PLY filename
        colors: Optional RGB colors (N x 3)
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w') as f:
        # PLY header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points_3d)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        
        if colors is not None:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        
        f.write("end_header\n")
        
        # PLY data
        if colors is None:
            # Generate colors based on height (Z coordinate)
            z_min, z_max = np.min(points_3d[:, 2]), np.max(points_3d[:, 2])
            z_range = z_max - z_min + 1e-8
            
            for point in points_3d:
                # Height-based coloring (blue to red)
                z_norm = (point[2] - z_min) / z_range
                
                if z_norm < 0.5:
                    r = int(255 * (0.5 - z_norm) * 2)
                    g = int(255 * z_norm * 2)
                    b = 0
                else:
                    r = 0
                    g = int(255 * (1 - z_norm) * 2)
                    b = int(255 * (z_norm - 0.5) * 2)
                
                f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {r} {g} {b}\n")
        else:
            for point, color in zip(points_3d, colors):
                r, g, b = int(color[0]), int(color[1]), int(color[2])
                f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {r} {g} {b}\n")


def save_reconstruction_data(data: Dict[str, Any], filename: str):
    """
    Save reconstruction data to pickle file.
    
    Args:
        data: Dictionary containing reconstruction data
        filename: Output filename
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'wb') as f:
        pickle.dump(data, f)


def load_reconstruction_data(filename: str) -> Dict[str, Any]:
    """
    Load reconstruction data from pickle file.
    
    Args:
        filename: Input filename
        
    Returns:
        Dictionary containing reconstruction data
    """
    with open(filename, 'rb') as f:
        return pickle.load(f)


def save_camera_poses_txt(poses: List[np.ndarray], filename: str):
    """
    Save camera poses in TXT format (COLMAP style).
    
    Args:
        poses: List of 4x4 pose matrices
        filename: Output filename
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w') as f:
        f.write("# Camera poses in format: ID QW QX QY QZ TX TY TZ\\n")
        
        for i, pose in enumerate(poses):
            R = pose[:3, :3]
            t = pose[:3, 3]
            
            # Convert rotation matrix to quaternion
            quat = rotation_matrix_to_quaternion(R)
            
            f.write(f"{i} {quat[0]:.8f} {quat[1]:.8f} {quat[2]:.8f} {quat[3]:.8f} ")
            f.write(f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f}\\n")


def save_points_3d_txt(points_3d: np.ndarray, filename: str, colors: np.ndarray = None):
    """
    Save 3D points in TXT format.
    
    Args:
        points_3d: 3D points array (N x 3)
        filename: Output filename
        colors: Optional RGB colors (N x 3)
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w') as f:
        f.write("# 3D points in format: ID X Y Z R G B\\n")
        
        for i, point in enumerate(points_3d):
            if colors is not None:
                r, g, b = int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])
            else:
                r, g, b = 128, 128, 128  # Default gray
            
            f.write(f"{i} {point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {r} {g} {b}\\n")


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """
    Convert rotation matrix to quaternion (w, x, y, z).
    
    Args:
        R: 3x3 rotation matrix
        
    Returns:
        Quaternion as [w, x, y, z]
    """
    trace = np.trace(R)
    
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2  # s = 4 * qw
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2  # s = 4 * qx
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2  # s = 4 * qy
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2  # s = 4 * qz
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    
    return np.array([qw, qx, qy, qz])


def export_to_colmap_format(points_3d: np.ndarray, camera_poses: List[np.ndarray],
                           observations: List[Tuple[int, int, np.ndarray]],
                           output_dir: str, image_names: List[str] = None,
                           camera_matrix: np.ndarray = None, image_width: int = 800, image_height: int = 600):
    """
    Export reconstruction results to COLMAP text format, including track information.
    
    Args:
        points_3d: 3D points array (N x 3)
        camera_poses: List of camera poses
        observations: List of (image_idx, point_3d_idx, point_2d)
        output_dir: Output directory
        image_names: Optional list of image names
        camera_matrix: Camera intrinsic matrix
        image_width: Image width
        image_height: Image height
    """
    os.makedirs(output_dir, exist_ok=True)

    # Invert observations for easier lookup: point3D_id -> list of (image_id, point2d_idx)
    point_to_observations = {i: [] for i in range(len(points_3d))}
    # Invert observations for easier lookup: image_id -> list of (point2d, point3d_id)
    image_to_observations = {i: [] for i in range(len(camera_poses))}

    # NOTE: The observation data from the SfM processor gives us the point_2d coordinates,
    # but the COLMAP format requires the index of that 2D point in the original feature list.
    # Since we don't have that index readily available here, we will use a placeholder
    # and write the 2D coordinates directly to the images.txt file. The downstream
    # colmap_input.py script doesn't use the point2D_idx anyway.
    
    point_2d_idx_placeholder = 0 # Placeholder for point2D_idx
    for img_idx, p3d_idx, p2d in observations:
        if p3d_idx < len(points_3d):
            point_to_observations[p3d_idx].append((img_idx + 1, point_2d_idx_placeholder))
        if img_idx < len(camera_poses):
            image_to_observations[img_idx].append((p2d, p3d_idx + 1))

    # 1. Export cameras.txt
    cameras_file = os.path.join(output_dir, 'cameras.txt')
    with open(cameras_file, 'w') as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        if camera_matrix is not None:
            fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
            cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
            f.write(f"1 PINHOLE {image_width} {image_height} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")
        else:
            # Fallback to default
            f.write(f"1 PINHOLE {image_width} {image_height} {max(image_width,image_height)} {max(image_width,image_height)} {image_width/2} {image_height/2}\n")

    # 2. Export images.txt
    images_file = os.path.join(output_dir, 'images.txt')
    with open(images_file, 'w') as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        
        for i, pose in enumerate(camera_poses):
            R = pose[:3, :3]
            t = pose[:3, 3]
            quat = rotation_matrix_to_quaternion(R)
            
            img_name = image_names[i] if image_names and i < len(image_names) else f"image_{i:04d}.jpg"
            
            # Line 1: Pose
            f.write(f"{i+1} {quat[0]:.8f} {quat[1]:.8f} {quat[2]:.8f} {quat[3]:.8f} ")
            f.write(f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f} 1 {img_name}\n")
            
            # Line 2: 2D observations
            obs_for_image = image_to_observations.get(i, [])
            line_parts = []
            for p2d, p3d_id in obs_for_image:
                line_parts.append(f"{p2d[0]:.6f} {p2d[1]:.6f} {p3d_id}")
            f.write(" ".join(line_parts) + "\n")

    # 3. Export points3D.txt
    points_file = os.path.join(output_dir, 'points3D.txt')
    with open(points_file, 'w') as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        
        for i, point in enumerate(points_3d):
            point_id = i + 1
            x, y, z = point[0], point[1], point[2]
            r, g, b = 128, 128, 128
            error = 0.0
            
            track_info = point_to_observations.get(i, [])
            track_str = " ".join([f"{img_id} {p2d_idx}" for img_id, p2d_idx in track_info])
            
            f.write(f"{point_id} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} {error:.6f} {track_str}\n")