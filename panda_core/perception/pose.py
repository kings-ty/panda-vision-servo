"""Model-based 6D pose from one RGB-D Observation (A2, docs/track-a/A2.md).

Order, as the plan specifies: HSV mask -> object point cloud -> voxel downsample ->
initialisation -> point-to-plane ICP. Two initialisations:

- ``fpfh``: FPFH + RANSAC, then 6-DOF point-to-plane ICP (the plan's method).
- ``plane_prior``: the plan's second fallback, a table-plane constraint. The table plane is fitted
  to the non-object pixels; the horizontal PCA of the object points gives (x, y, yaw) up to the
  180 degree ambiguity. The object's tilt is fixed to how the reference model rests on its base
  (largest downward convex-hull facet), and x, y, z and yaw are fitted by a 4-DOF point-to-plane
  ICP. The tilt is fixed because a top-down wrist view sees mostly the top bar, and tilts about
  the long axis fit those points equally well (free 6-DOF ICP converged to 10-13 degree tilts on
  the tuning seeds).

Points within ``min_height`` of the table are dropped first: the floor reflects the red object
and HSV picks up the reflection.

Registration runs scene -> model, so ICP fitness is the share of observed points the model
explains. ICP rmse is not used for confidence: against the decimated reference it mostly measures
model mismatch (about 4 mm even at the true pose). Confidence = fitness x IoU of the projected
model silhouette with the HSV mask x share of model points not under the table x share of the
visible model points that land on the object mask (free space, A2 retry 1). The same score picks
between candidates. The resting tilt is the hull facet the centre of mass stands on
(model.stable_up, A2 retry 1). Input is the Observation only; no ground truth.
"""
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import open3d as o3d

from ..geometry import backproject, project_points
from ..types import Observation, PoseEstimate
from .hsv import red_mask
from .model import ReferenceModel

reg = o3d.pipelines.registration


@dataclass
class PoseConfig:
    init: Literal["fpfh", "plane_prior"] = "plane_prior"
    voxel: float = 0.004            # m
    reference: Literal["decimated", "full"] = "decimated"
    rest: Literal["stable", "largest"] = "stable"   # resting-tilt rule (model.stable_up)
    min_points: int = 200           # object pixels needed to try
    max_points: int = 20000         # object pixels kept (random, seeded) before voxelising
    icp_max_dist: float = 0.01      # m, correspondence distance for the final ICP
    min_confidence: float = 0.29    # from scripts/a2_tune.py (tuning seeds 1000-1099 only)
    below_tol: float = 0.01         # m, model points this far under the table plane are impossible
    check_points: int = 12000       # reference points projected for the consistency check
    #                                 (retry 2: 4000 left holes in the close pre_grasp silhouette)
    upright_iters: int = 30         # 4-DOF ICP iterations
    upright: bool = True            # plane_prior: 4-DOF ICP with the model's resting tilt fixed
    refine_6dof: bool = False       # plane_prior: also try a free 6-DOF ICP after the 4-DOF fit
    max_tilt: float = 8.0           # deg; with refine_6dof, results tilting further are rejected
    min_height: float = 0.008       # m; object points closer to the table are dropped: the floor
    #                                 reflects the red object, and HSV picks the reflection up
    seed: int = 0                   # RANSAC and point subsampling
    plane_points: int = 3000        # non-object pixels used to fit the table plane
    mask_erode: int = 1             # px, drops boundary pixels
    # A2 retry 1 (R2, R3); chosen on the tuning seeds, docs/track-a/A2.md.
    free_space: bool = True         # confidence also uses the share of visible model points that
    #                                 land off the (dilated) object mask
    fs_margin: float = 0.01         # m; a model point is visible if not behind the observed depth
    fs_dilate: int = 3              # px, mask dilation for the free-space check
    long_offsets: tuple = ()        # m; extra initial positions along the long axis (R3: no
    #                                 gain on the tuning seeds and 7x slower, so off)
    long_offsets_border_only: bool = True   # only when the object mask touches the image border


def _cloud(points, normals=None):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if normals is not None:
        pc.normals = o3d.utility.Vector3dVector(normals)
    return pc


def _align(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _invalid(stamp, debug):
    return PoseEstimate(np.eye(4), 0.0, False, "perception", stamp), debug


class PoseEstimator:
    def __init__(self, cfg: PoseConfig, model: ReferenceModel):
        self.cfg = cfg
        self.model = model
        self.model_cloud = model.cloud()
        self.model_down = self.model_cloud.voxel_down_sample(cfg.voxel)
        self._model_fpfh = None
        idx = np.random.default_rng(0).choice(len(model.points),
                                              min(cfg.check_points, len(model.points)), replace=False)
        self._check_pts = model.points[idx]
        self._nns = o3d.core.nns.NearestNeighborSearch(
            o3d.core.Tensor(np.asarray(self.model_cloud.points), o3d.core.float64))
        self._nns.knn_index()
        self.last_debug: dict = {}

    # --- point clouds -------------------------------------------------------------------------
    def _object_points(self, obs: Observation, rng) -> np.ndarray:
        import cv2
        mask = red_mask(obs.rgb, roi_only=False)
        self._mask_full = mask.copy()
        if self.cfg.mask_erode:
            k = np.ones((2 * self.cfg.mask_erode + 1,) * 2, np.uint8)
            mask = cv2.erode(mask.astype(np.uint8), k).astype(bool)
        mask &= np.isfinite(obs.depth) & (obs.depth > 0)
        v, u = np.nonzero(mask)
        if len(u) > self.cfg.max_points:
            idx = rng.choice(len(u), self.cfg.max_points, replace=False)
            u, v = u[idx], v[idx]
        self._mask = mask
        return backproject(obs, u, v) if len(u) else np.zeros((0, 3))

    def _table_plane(self, obs: Observation, rng):
        """Support plane from non-object pixels: (unit normal pointing up, offset d), n.x + d = 0."""
        v, u = np.nonzero(~self._mask)
        idx = rng.choice(len(u), min(self.cfg.plane_points, len(u)), replace=False)
        pts = backproject(obs, u[idx], v[idx])
        o3d.utility.random.seed(self.cfg.seed)
        # Multithreaded RANSAC is not reproducible once depth is noisy (found in A3: 9 of 10
        # noisy scenes differed between runs); on one thread it is, at about 8 ms.
        threads = o3d.utility.get_max_threads()
        o3d.utility.set_max_threads(1)
        try:
            (a, b, c, d), _ = _cloud(pts).segment_plane(0.003, 3, 200)
        finally:
            o3d.utility.set_max_threads(threads)
        n = np.array([a, b, c])
        if n[2] < 0:
            n, d = -n, -d
        return n / np.linalg.norm(n), d / np.linalg.norm([a, b, c])

    # --- initialisation -----------------------------------------------------------------------
    def _init_plane_prior(self, scene_pts, plane, offsets=(0.0,)):
        n, d = plane
        # Frame with z along the table normal.
        x0 = np.cross([0, 1, 0], n)
        x0 /= np.linalg.norm(x0)
        y0 = np.cross(n, x0)
        B = np.stack([x0, y0, n], 1)                    # world <- table axes
        local = scene_pts @ B
        xy = local[:, :2]
        c = xy.mean(0)
        evals, evecs = np.linalg.eigh(np.cov((xy - c).T))
        major = evecs[:, np.argmax(evals)]
        yaw = np.arctan2(major[1], major[0])
        # Footprint centre: the middle of the extent along both principal axes, which is robust
        # to seeing more of one side than the other.
        axes = np.stack([major, [-major[1], major[0]]], 1)
        proj = (xy - c) @ axes
        centre = c + axes @ ((proj.max(0) + proj.min(0)) / 2)
        foot = B @ np.array([centre[0], centre[1], 0.0])
        foot -= n * (n @ foot + d)                      # onto the plane
        R_rest = _align(self.model.rest_up, np.array([0.0, 0.0, 1.0]))
        cands = []
        long_dir = B @ np.array([major[0], major[1], 0.0])
        for y in (yaw, yaw + np.pi):
            R = B @ np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]) \
                @ R_rest
            for off in offsets:
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, foot + off * long_dir
                cands.append(T)
        return cands

    def _init_fpfh(self, scene_down):
        cfg = self.cfg
        param = o3d.geometry.KDTreeSearchParamHybrid(radius=cfg.voxel * 5, max_nn=100)
        if self._model_fpfh is None:
            self._model_fpfh = reg.compute_fpfh_feature(self.model_down, param)
        scene_fpfh = reg.compute_fpfh_feature(scene_down, param)
        o3d.utility.random.seed(cfg.seed)
        res = self._ransac(scene_down, scene_fpfh)
        return [np.linalg.inv(res.transformation)]  # world <- object

    def _ransac(self, scene_down, scene_fpfh):
        cfg = self.cfg
        return reg.registration_ransac_based_on_feature_matching(
            scene_down, self.model_down, scene_fpfh, self._model_fpfh, True, cfg.voxel * 1.5,
            reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             reg.CorrespondenceCheckerBasedOnDistance(cfg.voxel * 1.5)],
            reg.RANSACConvergenceCriteria(100000, 0.999))

    def _consistency(self, obs, T, plane):
        import cv2
        n, d = plane
        pts = self._check_pts @ T[:3, :3].T + T[:3, 3]
        below = float(np.mean(pts @ n + d < -self.cfg.below_tol))
        (u, v), z = project_points(obs.T_world_cam, obs.intrinsics, pts)
        h, w = self._mask_full.shape
        ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        sil = np.zeros((h, w), np.uint8)
        sil[v[ok].astype(int), u[ok].astype(int)] = 1
        sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
        m = self._mask_full
        iou = float((sil & m).sum() / max((sil | m).sum(), 1))
        miss = 0.0
        if self.cfg.free_space:
            # Model points that should be seen (in the image, not behind the observed surface)
            # but land on pixels that are not the object. Points hidden by the fingers or out of
            # the image are not counted, so neither occlusion nor the image border is penalised.
            ui, vi = u[ok].astype(int), v[ok].astype(int)
            seen = z[ok] < obs.depth[vi, ui] + self.cfg.fs_margin
            if seen.any():
                miss = float(np.mean(~self._mask_dil[vi[seen], ui[seen]]))
        return iou, below, miss

    def _icp_upright(self, scene_down, T, n, dist):
        """Point-to-plane ICP over x, y, z and yaw about the table normal n; the tilt is kept.

        Open3D has no constrained ICP, so correspondences come from a nearest-neighbour index built
        once on the model, and the 4-DOF step is a linearised least-squares solve.
        """
        src = np.asarray(scene_down.points)
        tgt = np.asarray(self.model_cloud.points)
        tgt_n = np.asarray(self.model_cloud.normals)
        for _ in range(self.cfg.upright_iters):
            T_ow = np.linalg.inv(T)
            src_obj = src @ T_ow[:3, :3].T + T_ow[:3, 3]
            idx, d2 = self._nns.knn_search(o3d.core.Tensor(src_obj, o3d.core.float64), 1)
            idx, d2 = idx.numpy()[:, 0], d2.numpy()[:, 0]
            keep = d2 < dist ** 2
            if keep.sum() < 10:
                break
            corr = np.column_stack([np.flatnonzero(keep), idx[keep]])
            # Residuals in the world frame: model point q (moved by T) vs scene point p.
            q = tgt[corr[:, 1]] @ T[:3, :3].T + T[:3, 3]
            nq = tgt_n[corr[:, 1]] @ T[:3, :3].T
            p = src[corr[:, 0]]
            c = T[:3, 3]
            # Small motion of the model: rotation w about n through c, then translation t.
            dq = np.cross(n, q - c)                     # d q / d w
            A = np.column_stack([np.einsum("ij,ij->i", nq, dq), nq])   # [w, tx, ty, tz]
            b = np.einsum("ij,ij->i", nq, p - q)
            x, *_ = np.linalg.lstsq(A, b, rcond=None)
            w, t = x[0], x[1:]
            K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
            R = np.eye(3) + np.sin(w) * K + (1 - np.cos(w)) * K @ K
            step = np.eye(4)
            step[:3, :3] = R
            step[:3, 3] = c - R @ c + t
            T = step @ T
            if abs(w) < 1e-5 and np.linalg.norm(t) < 1e-5:
                break
        return T

    def _icp_6dof(self, scene_down, T, dists):
        T_obj_world = np.linalg.inv(T)
        for dist in dists:
            r = reg.registration_icp(scene_down, self.model_cloud, dist, T_obj_world,
                                     reg.TransformationEstimationPointToPlane(),
                                     reg.ICPConvergenceCriteria(max_iteration=50))
            T_obj_world = r.transformation
        return np.linalg.inv(T_obj_world), r

    def _refine(self, scene_down, T0, n):
        """Refined (pose, registration result) options for one initial candidate."""
        cfg = self.cfg
        coarse_fine = (cfg.icp_max_dist * 3, cfg.icp_max_dist)
        if cfg.init == "fpfh" or not cfg.upright:
            return [self._icp_6dof(scene_down, T0, coarse_fine)]
        T_up = T0
        for dist in coarse_fine:
            T_up = self._icp_upright(scene_down, T_up, n, dist)
        options = [(T_up, reg.evaluate_registration(scene_down, self.model_cloud, cfg.icp_max_dist,
                                                    np.linalg.inv(T_up)))]
        if cfg.refine_6dof:
            T6, r6 = self._icp_6dof(scene_down, T_up, (cfg.icp_max_dist,))
            tilt = np.degrees(np.arccos(np.clip(T6[:3, 2] @ n, -1, 1)))
            if tilt <= cfg.max_tilt:
                options.append((T6, r6))
        return options

    # --- main ---------------------------------------------------------------------------------
    def estimate(self, obs: Observation) -> PoseEstimate:
        if self.cfg.init != "fpfh":
            return self._estimate(obs)
        # Open3D's RANSAC and ICP are multithreaded and not bit-reproducible even with a fixed
        # seed; on one thread they are (A2 criterion 7). plane_prior is reproducible as is.
        threads = o3d.utility.get_max_threads()
        o3d.utility.set_max_threads(1)
        try:
            return self._estimate(obs)
        finally:
            o3d.utility.set_max_threads(threads)

    def _estimate(self, obs: Observation) -> PoseEstimate:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        t = {"start": time.perf_counter()}
        dbg: dict = {"init": cfg.init, "reference": self.model.kind}
        pts = self._object_points(obs, rng)
        dbg["object_pixels"] = int(self._mask.sum())
        t["mask"] = time.perf_counter()
        if len(pts) < cfg.min_points:
            dbg["reason"] = "too few object points"
            est, self.last_debug = _invalid(obs.stamp, dbg)
            return est

        plane = self._table_plane(obs, rng)
        height = pts @ plane[0] + plane[1]
        dbg["dropped_near_table"] = int((height < cfg.min_height).sum())
        pts = pts[height >= cfg.min_height]
        if len(pts) < cfg.min_points:
            dbg["reason"] = "too few object points above the table"
            est, self.last_debug = _invalid(obs.stamp, dbg)
            return est
        scene_down = _cloud(pts).voxel_down_sample(cfg.voxel)
        scene_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=cfg.voxel * 3, max_nn=30))
        scene_down.orient_normals_towards_camera_location(obs.T_world_cam[:3, 3])
        dbg["scene_points"] = len(scene_down.points)
        t["cloud"] = time.perf_counter()

        m = self._mask_full
        border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
        if cfg.free_space:
            import cv2
            k = np.ones((2 * cfg.fs_dilate + 1,) * 2, np.uint8)
            self._mask_dil = cv2.dilate(m.astype(np.uint8), k).astype(bool)
        offsets = (0.0,)
        if cfg.long_offsets and (border or not cfg.long_offsets_border_only):
            offsets = (0.0,) + tuple(cfg.long_offsets)
        cands = (self._init_plane_prior(pts, plane, offsets) if cfg.init == "plane_prior"
                 else self._init_fpfh(scene_down))
        t["init"] = time.perf_counter()

        best = None
        for T0 in cands:
            for T, r in self._refine(scene_down, T0, plane[0]):
                iou, below, miss = self._consistency(obs, T, plane)
                score = r.fitness * iou * (1 - below) * (1 - miss)
                if best is None or score > best[0]:
                    best = (score, r.fitness, r.inlier_rmse, T, iou, below, miss)
        t["icp"] = time.perf_counter()

        score, fitness, rmse, T, iou, below, miss = best
        dbg.update(candidates=len(cands), fitness=float(fitness), rmse=float(rmse), iou=iou,
                   below_table=below, free_space_miss=miss, mask_on_border=border,
                   ms_mask=(t["mask"] - t["start"]) * 1e3, ms_cloud=(t["cloud"] - t["mask"]) * 1e3,
                   ms_init=(t["init"] - t["cloud"]) * 1e3, ms_icp=(t["icp"] - t["init"]) * 1e3,
                   ms_total=(t["icp"] - t["start"]) * 1e3)
        self.last_debug = dbg
        return PoseEstimate(T, float(score), bool(score >= cfg.min_confidence), "perception",
                            obs.stamp)
