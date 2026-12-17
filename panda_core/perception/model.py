"""Reference point cloud of the object for pose estimation, built from the STL.

The default reference is a decimated copy of the STL, so the estimator does not use the exact
mesh the simulator renders (that would make the accuracy optimistic, AUDIT section 6).
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import open3d as o3d
import trimesh

from .. import REPO_ROOT

OBJECT_STL = "object_h150mm_rot_x.stl"


@dataclass(frozen=True)
class ReferenceModel:
    kind: str
    points: np.ndarray    # (N, 3) object frame, m
    normals: np.ndarray   # (N, 3) unit, outward where the mesh orientation allows
    faces: int            # triangle count of the mesh the points were sampled from
    rest_up: np.ndarray   # (3,) object-frame direction that points up when it rests on its base

    def cloud(self) -> o3d.geometry.PointCloud:
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self.points))
        pc.normals = o3d.utility.Vector3dVector(self.normals)
        return pc


@lru_cache(maxsize=4)
def load_reference(kind: Literal["decimated", "full"] = "decimated", n_points: int = 20000,
                   decimate_ratio: float = 0.05, stl: str | None = None,
                   rest: Literal["stable", "largest"] = "stable") -> ReferenceModel:
    mesh = o3d.io.read_triangle_mesh(str(Path(stl) if stl else REPO_ROOT / OBJECT_STL))
    if kind == "decimated":
        mesh = mesh.simplify_quadric_decimation(int(len(mesh.triangles) * decimate_ratio))
    elif kind != "full":
        raise ValueError(kind)
    rest_up = (stable_up if rest == "stable" else resting_up)(np.asarray(mesh.vertices),
                                                                np.asarray(mesh.triangles))
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    o3d.utility.random.seed(0)
    pc = mesh.sample_points_uniformly(n_points, use_triangle_normal=True)
    return ReferenceModel(kind, np.asarray(pc.points).copy(), np.asarray(pc.normals).copy(),
                          len(mesh.triangles), rest_up)


def resting_up(vertices, triangles, max_tilt_deg: float = 15.0) -> np.ndarray:
    """A2 first attempt, kept for comparison: the outward normal of the largest
    convex-hull facet facing down (within max_tilt_deg of -z), negated.

    The scanned base is not flat, so the object stands a few degrees off its z axis. A top-down
    wrist view cannot tell that tilt apart from others, so the estimator takes it from the model.
    """
    hull = trimesh.Trimesh(vertices, triangles, process=False).convex_hull
    best, area = np.array([0.0, 0.0, 1.0]), 0.0
    for nrm, a in zip(hull.facets_normal, hull.facets_area):
        if -nrm[2] >= np.cos(np.radians(max_tilt_deg)) and a > area:
            best, area = -np.asarray(nrm), a
    return best / np.linalg.norm(best)


def _inside_convex(points2d: np.ndarray, q: np.ndarray) -> bool:
    import cv2
    hull = cv2.convexHull((points2d * 1e4).astype(np.float32))
    return cv2.pointPolygonTest(hull, (float(q[0] * 1e4), float(q[1] * 1e4)), False) >= 0


def stable_up(vertices, triangles, max_tilt_deg: float = 15.0) -> np.ndarray:
    """Up direction when the object stands on its base, from the mesh alone.

    A rigid body on a plane rests on a convex-hull facet only if its centre of mass, dropped along
    the facet normal, lands inside the facet. Among the facets facing down (within max_tilt_deg of
    -z) that pass, the one with the lowest centre of mass is taken. The centre of mass is the
    volume centroid of the convex hull: the scan is not watertight, so the mesh's own volume is
    not defined. (A2 retry 1: the largest facet, resting_up, was 2.3 degrees off in simulation.)
    """
    hull = trimesh.Trimesh(vertices, triangles, process=False).convex_hull
    com = hull.center_mass
    groups = [list(f) for f in hull.facets]
    used = {i for f in groups for i in f}
    groups += [[i] for i in range(len(hull.faces)) if i not in used]
    best, height = None, np.inf
    for g in groups:
        n = np.asarray(hull.face_normals[g[0]])
        if -n[2] < np.cos(np.radians(max_tilt_deg)):
            continue
        v = hull.vertices[np.unique(hull.faces[g])]
        x = np.cross(n, [1.0, 0.0, 0.0])
        x /= np.linalg.norm(x)
        y = np.cross(n, x)
        if not _inside_convex(np.c_[v @ x, v @ y], np.array([com @ x, com @ y])):
            continue
        h = float((com - v[0]) @ -n)          # COM height above this facet's plane
        if h < height:
            best, height = -n, h
    if best is None:
        return resting_up(vertices, triangles, max_tilt_deg)
    return best / np.linalg.norm(best)
