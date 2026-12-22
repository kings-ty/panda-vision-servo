"""Damped least-squares IK for the 7 arm joints, on the TCP (the fingertip pads' midpoint).

The TCP is a point fixed in the hand frame: the midpoint of the last box geom of each finger, the
fingertip pad that touches the object (geoms 73/80 in this model). The first box (70/77) sits at
the finger root, only 3.4 mm below the palm; using it put the palm 32 mm into the object (A4.md,
A4 extension). The fingers are symmetric, so the TCP does not depend on the opening.

`palm_to_tcp` is how far the TCP lies below the palm's lowest point between the fingers (hand
visual mesh, |y| <= 40 mm: the open fingers' inner faces), along the hand z axis.
Kinematics run on a private MjData that holds only arm joint values; nothing here reads the object.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray
    pos_err: float        # m
    rot_err_deg: float
    converged: bool


def _pad_geom(m: mujoco.MjModel, body: str) -> int:
    b = m.body(body).id
    return max(g for g in range(m.ngeom)
               if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)


def hand_mesh_vertices(m: mujoco.MjModel) -> np.ndarray:
    """All hand-body mesh vertices in the hand frame (visual meshes included: the real shape)."""
    hand = m.body("hand").id
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == hand and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            did = m.geom_dataid[g]
            a, n = m.mesh_vertadr[did], m.mesh_vertnum[did]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            out.append(m.mesh_vert[a:a + n] @ R.reshape(3, 3).T + m.geom_pos[g])
    return np.vstack(out)


class ArmIK:
    def __init__(self, model: mujoco.MjModel, damping: float = 1e-2, iters: int = 300,
                 tol_pos: float = 1e-5, tol_rot: float = 1e-4):
        self.m = model
        self.d = mujoco.MjData(model)
        self.hand = model.body("hand").id
        self.qadr = [model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS]
        self.dof = [model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS]
        self.lo = np.array([model.jnt_range[model.joint(j).id][0] for j in ARM_JOINTS])
        self.hi = np.array([model.jnt_range[model.joint(j).id][1] for j in ARM_JOINTS])
        self.lam2, self.iters, self.tol_pos, self.tol_rot = damping ** 2, iters, tol_pos, tol_rot
        self.pad_geoms = (_pad_geom(model, "left_finger"), _pad_geom(model, "right_finger"))
        mujoco.mj_kinematics(model, self.d)
        mid = 0.5 * (self.d.geom_xpos[self.pad_geoms[0]] + self.d.geom_xpos[self.pad_geoms[1]])
        R = self.d.xmat[self.hand].reshape(3, 3)
        self.tcp_in_hand = R.T @ (mid - self.d.xpos[self.hand])
        hv = hand_mesh_vertices(model)
        palm_z = float(hv[np.abs(hv[:, 1]) <= 0.040, 2].max())
        self.palm_to_tcp = float(self.tcp_in_hand[2] - palm_z)
        self._J = np.zeros((6, model.nv))

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        """TCP position (m) and hand rotation for arm joints q."""
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.hand].reshape(3, 3).copy()
        return self.d.xpos[self.hand] + R @ self.tcp_in_hand, R

    def solve(self, p_target, R_target, q0) -> IKResult:
        q = np.clip(np.asarray(q0, float), self.lo, self.hi)
        e = np.full(6, np.inf)
        for _ in range(self.iters):
            p, R = self.fk(q)
            e = np.r_[p_target - p, 0.5 * sum(np.cross(R[:, i], R_target[:, i]) for i in range(3))]
            if np.linalg.norm(e[:3]) < self.tol_pos and np.linalg.norm(e[3:]) < self.tol_rot:
                break
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jac(self.m, self.d, self._J[:3], self._J[3:], p, self.hand)
            J = self._J[:, self.dof]
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam2 * np.eye(6), e)
            q = np.clip(q + dq, self.lo, self.hi)
        p, R = self.fk(q)
        pe = float(np.linalg.norm(p_target - p))
        re = float(np.degrees(np.arccos(np.clip((np.trace(R.T @ R_target) - 1) / 2, -1, 1))))
        return IKResult(q, pe, re, pe < 1e-3 and re < 0.5)
