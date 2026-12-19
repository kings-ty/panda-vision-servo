"""Camera geometry with no simulator dependency, shared by sim, perception and evaluation."""
import numpy as np

from .types import CameraIntrinsics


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


def project_points(T_world_cam: np.ndarray, intr: CameraIntrinsics, p_world: np.ndarray):
    """Continuous pixel coordinates (u, v) of world points and their optical depth z."""
    p = (p_world - T_world_cam[:3, 3]) @ T_world_cam[:3, :3]
    z = p[..., 2]
    return np.stack([intr.fx * p[..., 0] / z + intr.cx, intr.fy * p[..., 1] / z + intr.cy]), z
