"""Pose error metrics (A2/A3). Object symmetry: approximately z-axis 180 degrees."""
from dataclasses import dataclass

import numpy as np

RZ180 = np.diag([-1.0, -1.0, 1.0])
DIAMETER = 0.2534          # m, AUDIT section 0.4
ADDS_SUCCESS = 0.1 * DIAMETER
GRASP_XY = 0.010           # m
GRASP_YAW = 10.0           # deg, mod 180
GRASP_Z = 0.010            # m
GRASP_TILT = 10.0          # deg, angle between the object z axes


def _closest(a, b, chunk=1000) -> np.ndarray:
    """For each point of a, the distance to the nearest point of b (brute force)."""
    out = np.empty(len(a))
    bb = (b ** 2).sum(1)
    for i in range(0, len(a), chunk):
        x = a[i:i + chunk]
        d2 = (x ** 2).sum(1)[:, None] - 2 * x @ b.T + bb[None]
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(1), 0))
    return out


def rot_err_deg(Ra, Rb) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def yaw_deg(R) -> float:
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


@dataclass
class PoseErrors:
    trans_mm: float
    xy_mm: float
    rot_deg: float
    rot_sym_deg: float
    yaw_err_mod180_deg: float
    z_mm: float
    tilt_err_deg: float
    add_mm: float
    adds_mm: float
    adds_success: bool
    grasp_ok: bool


def pose_errors(T_est, T_gt, model_points) -> PoseErrors:
    """model_points: object-frame points, about 2000 (ADD-S is brute force)."""
    Re, te, Rg, tg = T_est[:3, :3], T_est[:3, 3], T_gt[:3, :3], T_gt[:3, 3]
    pe = model_points @ Re.T + te
    pg = model_points @ Rg.T + tg
    add = np.linalg.norm(pe - pg, axis=1).mean()
    adds = _closest(pg, pe).mean()
    dyaw = (yaw_deg(Re) - yaw_deg(Rg)) % 180.0
    dyaw = min(dyaw, 180.0 - dyaw)
    xy = float(np.linalg.norm(te[:2] - tg[:2]) * 1e3)
    z = float(abs(te[2] - tg[2]) * 1e3)
    tilt = float(np.degrees(np.arccos(np.clip(Re[:, 2] @ Rg[:, 2], -1, 1))))
    return PoseErrors(
        trans_mm=float(np.linalg.norm(te - tg) * 1e3), xy_mm=xy,
        rot_deg=rot_err_deg(Re, Rg), rot_sym_deg=min(rot_err_deg(Re, Rg), rot_err_deg(Re @ RZ180, Rg)),
        yaw_err_mod180_deg=float(dyaw), z_mm=z, tilt_err_deg=tilt, add_mm=float(add * 1e3), adds_mm=float(adds * 1e3),
        adds_success=bool(adds < ADDS_SUCCESS), grasp_ok=bool(xy <= GRASP_XY * 1e3 and dyaw <= GRASP_YAW
                                                     and z <= GRASP_Z * 1e3 and tilt <= GRASP_TILT))
