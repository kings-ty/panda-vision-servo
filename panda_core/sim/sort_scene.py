"""ARM-style sorting scene (docs/arm/S1.md): cans on the floor in front of the arm and two
open-top bins, built at load time with MjSpec from the A4 model. No model file is edited.

The A4 plate body is turned into the first can; further cans are added as free bodies, and every
keyframe's qpos is extended to match. `select(i)` makes can i the object that the GT pose,
segmentation and the A4 monitor refer to.
"""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .scene import SCENE_XML, OBJECT_STL, SceneConfig, SimScene


@dataclass(frozen=True)
class Can:
    name: str
    mass: float          # kg
    radius: float = 0.033
    height: float = 0.115
    rgba: tuple = (0.75, 0.75, 0.78, 1.0)


@dataclass(frozen=True)
class Bin:
    name: str
    centre: tuple        # (x, y), m
    rgba: tuple
    inner: float = 0.20  # m, square inner side
    wall_h: float = 0.10
    wall_t: float = 0.01


CANS = (Can("can_empty", 0.015), Can("can_full", 0.35, rgba=(0.85, 0.15, 0.15, 1.0)))
BINS = (Bin("bin_green", (0.55, -0.30), (0.15, 0.6, 0.2, 1.0)),
        Bin("bin_blue", (0.55, 0.30), (0.15, 0.3, 0.8, 1.0)))
CAN_AREA = (0.60, 0.00)          # centre of the start area
CAN_AREA_HALF = 0.05             # m: uniform +- in x and y
CAN_MIN_GAP = 0.03               # m between can walls at the start


def _footprint(xy, yaw, can, lying):
    """2-D axis segment of a can's footprint: a point if upright; if lying, from the bottom centre
    along the axis, which Rz(yaw) Rx(90 deg) turns to (sin yaw, -cos yaw)."""
    xy = np.asarray(xy, float)
    if not lying:
        return xy, xy
    return xy, xy + can.height * np.array([np.sin(yaw), -np.cos(yaw)])


def _seg_dist(a0, a1, b0, b1, n=50):
    """Distance between two 2-D segments (sampled; enough for a placement check)."""
    t = np.linspace(0, 1, n)[:, None]
    pa, pb = a0 + t * (a1 - a0), b0 + t * (b1 - b0)
    return float(np.min(np.linalg.norm(pa[:, None] - pb[None], axis=2)))


def _cylinder_inertia(m, r, h):
    ixx = m * (3 * r * r + h * h) / 12
    return [ixx, ixx, m * r * r / 2]


def build_sort_model(repo_root: Path, cans=CANS, bins=BINS) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(repo_root / SCENE_XML))
    for mesh in spec.meshes:
        if mesh.name == "aligned_object":
            mesh.file = str(repo_root / OBJECT_STL)
    first = spec.body("box")
    first.name = cans[0].name
    for g in list(first.geoms):
        spec.delete(g)
    bodies = [first]
    for c in cans[1:]:
        b = spec.worldbody.add_body(name=c.name, pos=[0, 0, 0])
        b.add_freejoint()
        bodies.append(b)
    for b, c in zip(bodies, cans):
        b.explicitinertial = True
        b.mass = c.mass
        b.ipos = [0, 0, c.height / 2]
        b.inertia = _cylinder_inertia(c.mass, c.radius, c.height)
        # origin at the bottom centre, as the A4 object; contype 3 so cans also touch each other
        b.add_geom(name=c.name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c.radius, c.height / 2, 0],
                   pos=[0, 0, c.height / 2], rgba=list(c.rgba), condim=3, friction=[1, 0.03, 0.003],
                   contype=3, conaffinity=1, solref=[0.01, 1])
    for bn in bins:
        x, y = bn.centre
        b = spec.worldbody.add_body(name=bn.name, pos=[x, y, 0])
        a, t, h = bn.inner / 2, bn.wall_t, bn.wall_h
        parts = [("floor", [a + t, a + t, t / 2], [0, 0, t / 2]),
                 ("wall_px", [t / 2, a + t, h / 2], [a + t / 2, 0, h / 2]),
                 ("wall_nx", [t / 2, a + t, h / 2], [-a - t / 2, 0, h / 2]),
                 ("wall_py", [a, t / 2, h / 2], [0, a + t / 2, h / 2]),
                 ("wall_ny", [a, t / 2, h / 2], [0, -a - t / 2, h / 2])]
        for part, size, pos in parts:
            b.add_geom(name=f"{bn.name}_{part}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos,
                       rgba=list(bn.rgba), contype=1, conaffinity=1)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720    # video frames
    for k in spec.keys:
        k.qpos = list(k.qpos) + [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] * (len(cans) - 1)
    return spec.compile()


class SortScene(SimScene):
    OBJECT = CANS[0].name

    def __init__(self, cfg: SceneConfig | None = None, cans=CANS, bins=BINS):
        self.cans, self.bins = tuple(cans), tuple(bins)
        self.lying = (False,) * len(self.cans)   # stress test (docs/arm/STRESS_CB.md): can i starts on its side
        self.OBJECT = self.cans[0].name
        super().__init__(cfg)
        m = self.model
        self.can_bodies = [m.body(c.name).id for c in self.cans]
        self.can_geoms = [m.geom(c.name).id for c in self.cans]
        self._can_qadr = [m.jnt_qposadr[m.body_jntadr[b]] for b in self.can_bodies]
        self.select(0)

    def _build_model(self):
        return build_sort_model(Path(self.cfg.repo_root), self.cans, self.bins)

    def select(self, i: int) -> None:
        """Make can i the object of the GT pose, segmentation and A4 monitor."""
        self.target = i
        self.object_body, self.object_geom = self.can_bodies[i], self.can_geoms[i]
        self._obj_qadr = self._can_qadr[i]

    def bin(self, name: str) -> Bin:
        return next(b for b in self.bins if b.name == name)

    def reset(self, seed: int, arm_pose: str | None = None) -> None:
        """Cans upright at seeded, non-overlapping spots in the start area; settle; move the arm."""
        rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        for _ in range(1000):        # draw all spots together; redraw all if any two are too close
            xys = [np.asarray(CAN_AREA) + rng.uniform(-CAN_AREA_HALF, CAN_AREA_HALF, 2) for _ in self.cans]
            # yaws are drawn here only if a can lies (its footprint depends on the yaw); with all cans
            # upright they are drawn after the loop, as in step 1, so step 1's layouts are unchanged
            yaws = [rng.uniform(0, 2 * np.pi) for _ in self.cans] if any(self.lying) else [0.0] * len(self.cans)
            segs = [_footprint(xy, yaw, c, ly) for xy, yaw, c, ly in zip(xys, yaws, self.cans, self.lying)]
            if all(_seg_dist(*segs[i], *segs[j]) >= self.cans[i].radius + self.cans[j].radius + CAN_MIN_GAP
                   for i in range(len(self.cans)) for j in range(i + 1, len(self.cans))):
                break
        else:
            raise RuntimeError("no room for the cans")
        for c, a, xy, yaw, ly in zip(self.cans, self._can_qadr, xys, yaws, self.lying):
            if not any(self.lying):
                yaw = rng.uniform(0, 2 * np.pi)
            qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            if ly:      # on its side: 90 deg about x, then the yaw; the origin (bottom centre) at z = r
                q = np.zeros(4)
                mujoco.mju_mulQuat(q, qz, np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]))
                d.qpos[a:a + 3] = [xy[0], xy[1], c.radius + 0.002]
                d.qpos[a + 3:a + 7] = q
            else:
                d.qpos[a:a + 3] = [xy[0], xy[1], 0.002]
                d.qpos[a + 3:a + 7] = qz
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, round(self.cfg.settle_s / m.opt.timestep))
        self.set_arm(arm_pose or self.cfg.arm_pose)
        self.select(0)
        self.seed = seed

    def set_can_friction(self, mu: float) -> None:
        """Finger-can sliding friction (both fingers and every can; MuJoCo takes the pair's max,
        so floor and bin contacts, at 1.0, are unchanged). Stress test C."""
        if not 0 < mu <= 1.0:
            raise ValueError(f"mu must be in (0, 1], got {mu}")
        m = self.model
        fingers = {m.body("left_finger").id, m.body("right_finger").id}
        for g in range(m.ngeom):
            if (m.geom_bodyid[g] in fingers and m.geom_contype[g]) or g in self.can_geoms:
                m.geom_friction[g, 0] = mu

    # Evaluation only.
    def can_pose(self, i: int) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[self.can_bodies[i]].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.can_bodies[i]]
        return T
