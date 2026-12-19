"""Pinhole intrinsics and optical-frame extrinsics for a MuJoCo camera."""
import mujoco
import numpy as np

from ..geometry import backproject, pixel_rays  # noqa: F401  (re-exported)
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
