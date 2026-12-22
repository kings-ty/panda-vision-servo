"""Pinhole intrinsics and optical-frame extrinsics for a MuJoCo camera."""
import mujoco
import numpy as np

from ..types import CameraIntrinsics

# MuJoCo cameras look along -z with +y up; the ROS optical frame looks along +z with +y down.
MJ_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])


def intrinsics_from_fovy(width: int, height: int, fovy_deg: float) -> CameraIntrinsics:
    # MuJoCo's fovy is vertical and its pixels are square.
    f = (height / 2) / np.tan(np.deg2rad(fovy_deg) / 2)
    return CameraIntrinsics(width, height, f, f, width / 2, height / 2)


def optical_extrinsics(data: mujoco.MjData, cam_id: int) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = data.cam_xmat[cam_id].reshape(3, 3) @ MJ_TO_OPTICAL
    T[:3, 3] = data.cam_xpos[cam_id]
    return T


def pixel_rays(intr: CameraIntrinsics, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Optical-frame directions with z = 1 through pixel centres (u + 0.5, v + 0.5)."""
    x = (np.asarray(u) + 0.5 - intr.cx) / intr.fx
    y = (np.asarray(v) + 0.5 - intr.cy) / intr.fy
    return np.stack([x, y, np.ones_like(x, dtype=float)], axis=-1)


def backproject(obs, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """World points for pixels (u, v) of an Observation, using its depth."""
    p_cam = pixel_rays(obs.intrinsics, u, v) * obs.depth[v, u][:, None]
    T = obs.T_world_cam
    return p_cam @ T[:3, :3].T + T[:3, 3]
