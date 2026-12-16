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
                   decimate_ratio: float = 0.05, stl: str | None = None) -> ReferenceModel:
    mesh = o3d.io.read_triangle_mesh(str(Path(stl) if stl else REPO_ROOT / OBJECT_STL))
    if kind == "decimated":
        mesh = mesh.simplify_quadric_decimation(int(len(mesh.triangles) * decimate_ratio))
    elif kind != "full":
        raise ValueError(kind)
    rest_up = resting_up(np.asarray(mesh.vertices), np.asarray(mesh.triangles))
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    o3d.utility.random.seed(0)
    pc = mesh.sample_points_uniformly(n_points, use_triangle_normal=True)
    return ReferenceModel(kind, np.asarray(pc.points).copy(), np.asarray(pc.normals).copy(),
                          len(mesh.triangles), rest_up)


def resting_up(vertices, triangles, max_tilt_deg: float = 15.0) -> np.ndarray:
    """Up direction when the object stands on its base: the outward normal of the largest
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
