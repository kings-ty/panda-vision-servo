"""Measurements behind the A1 criteria (docs/track-a/A1.md). Evaluation only: uses ground truth."""
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from .sim.camera import backproject, pixel_rays
from .sim.scene import OBJECT_STL, SimScene


@lru_cache(maxsize=2)
def object_mesh(repo_root: str) -> trimesh.Trimesh:
    return trimesh.load(Path(repo_root) / OBJECT_STL, force="mesh")


def backprojection_errors(scene: SimScene, obs, mask, max_points: int = 2000, seed: int = 0):
    """Distance (m) from back-projected object pixels to the STL surface, in the object frame."""
    v, u = np.nonzero(mask)
    if len(u) > max_points:
        idx = np.random.default_rng(seed).choice(len(u), max_points, replace=False)
        u, v = u[idx], v[idx]
    p_world = backproject(obs, u, v)
    T = scene.gt_object_pose().T_world_obj
    p_obj = (p_world - T[:3, 3]) @ T[:3, :3]
    _, dist, _ = trimesh.proximity.closest_point(object_mesh(scene.cfg.repo_root), p_obj)
    return dist


def depth_vs_ray(scene: SimScene, obs, n: int = 200, seed: int = 0):
    """For random object/floor pixels: |depth - optical z of mj_ray hit| and |depth - ray length|.

    Rays are cast from the camera through pixel centres built from K, against geom group 0 only
    (object and floor), and kept only when the hit geom is the one the segmentation shows.
    """
    m, d = scene.model, scene.data
    seg = scene._render(segmentation=True)[..., 0]
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(np.isin(seg, [scene.object_geom, scene.floor_geom]))
    pick = rng.choice(cand, min(n * 3, len(cand)), replace=False)
    R = obs.T_world_cam[:3, :3]
    origin = obs.T_world_cam[:3, 3]
    group = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    gid = np.array([-1], np.int32)
    err_z, err_len = [], []
    for flat in pick:
        v, u = divmod(int(flat), obs.intrinsics.width)
        ray = pixel_rays(obs.intrinsics, np.array([u]), np.array([v]))[0]
        norm = np.linalg.norm(ray)
        dist = mujoco.mj_ray(m, d, origin, R @ (ray / norm), group, 1, -1, gid)
        if dist < 0 or gid[0] != seg[v, u]:
            continue
        z = dist / norm
        err_z.append(abs(obs.depth[v, u] - z))
        err_len.append(abs(obs.depth[v, u] - dist))
        if len(err_z) == n:
            break
    return np.array(err_z), np.array(err_len)


def project(obs, p_world: np.ndarray) -> np.ndarray:
    """Pixel coordinates (u, v), continuous, pixel centres at integer + 0.5."""
    T = obs.T_world_cam
    p = (p_world - T[:3, 3]) @ T[:3, :3]
    k = obs.intrinsics
    return np.stack([k.fx * p[..., 0] / p[..., 2] + k.cx,
                     k.fy * p[..., 1] / p[..., 2] + k.cy]), p[..., 2]


def mask_bbox(mask):
    v, u = np.nonzero(mask)
    return u.min(), v.min(), u.max() + 1, v.max() + 1


@lru_cache(maxsize=2)
def surface_samples(repo_root: str, n: int = 600_000) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(object_mesh(repo_root), n, seed=0)
    return np.asarray(pts)


def silhouette_offset_px(scene: SimScene, obs, mask) -> float:
    """Mean px by which the object mask sticks out of the STL silhouette projected with GT, K, T.

    Mask pixels outside the silhouette divided by the mask's perimeter in px. Occlusion only removes
    mask pixels, so a correct camera model gives about 0. Unlike criteria 1 and 2 this catches
    errors that slide points along the surface (lateral camera offsets, small fovy errors).
    """
    import cv2
    T = scene.gt_object_pose().T_world_obj
    pw = surface_samples(scene.cfg.repo_root) @ T[:3, :3].T + T[:3, 3]
    (u, v), z = project(obs, pw)
    h, w = mask.shape
    ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    sil = np.zeros((h, w), np.uint8)
    sil[v[ok].astype(int), u[ok].astype(int)] = 1
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    perimeter = int((mask & ~inner).sum())
    return float((mask & ~sil).sum() / max(perimeter, 1))
