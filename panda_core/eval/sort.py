"""ARM-style sorting episodes (docs/arm/S1.md): pick every can with the A4 pose grasp and place
it in the green bin; classify where each can ends up; score it.

Control sees only SimRobot and a PoseEstimate. With `pose_gt` the estimate is the can's GT
position. A can is symmetric about its axis, so its yaw is undefined: the estimate takes the yaw
that lines the can's y axis up with the hand's current closing axis (the least wrist turn).
Evaluation hooks read MjData.
"""
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from ..grasp import GraspConfig, PoseGrasp
from ..sim import variants
from ..sim.robot import SimRobot
from ..sim.sort_scene import CAN_AREA, CAN_AREA_HALF, SortScene
from ..types import PoseEstimate

TARGET_BIN = "bin_green"          # every can goes here in step 1
SLOT_OFFSETS = [(-0.04, -0.04), (0.04, 0.04), (-0.04, 0.04), (0.04, -0.04)]   # m, diagonal first
SCORE = {"sorted": 10, "wrong_bin": -10, "floor": -5, "not_moved": 0}
NOSLIP = 5                        # as A4 (eval/a4.py)
LIFTED_M = 0.03                   # a can whose origin rose this far above its start was carried


@dataclass(frozen=True)
class Grip:
    """Gripper and contact settings of an episode. The default is step 1's (A4 gripper, pyramidal
    cone); `STRONG` is step 2's (docs/arm/S2-S4.md): kp 1400 and the elliptic cone, as in B1.
    Applied after the scene has settled, so each seed's start layout is unchanged."""
    kp: float = 350.0
    cone: str = "pyramidal"
    multiccd: bool = False      # several contact points per convex pair (finger pad vs cylinder)
    impratio: float = 1.0
    can_condim: int = 3         # 4: + torsional, 6: + rolling friction (patch-like)
    iterations: int | None = None   # solver iterations; None = as loaded (5)


STEP1 = Grip()
# step 2, chosen on exploration seeds 9000-9019 (docs/arm/S2.md): a flat pad on a cylinder is a line
# contact; with one point per pad MuJoCo puts the two points at different heights and one pad
# carries the weight. multiccd gives several points; condim 6 adds the can's torsional and rolling
# friction (0.03, 0.003 as loaded), which stands in for the pad's contact patch.
STRONG = Grip(kp=1400.0, cone="elliptic", multiccd=True, can_condim=6)
STRONG_PLAIN = Grip(kp=1400.0, cone="elliptic")     # the draft's step 2, kept for the record
_CONE = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}


FINGER_OUT_M = 0.066     # open finger's outer face from the TCP along the closing axis (hand model)
FINGER_HALF_W = 0.011    # finger half width across the closing axis
AVOID_CLEAR_M = 0.010    # wanted gap between an open finger and a neighbouring can


def closing_axis_clearance(c_xy, u, others) -> float:
    """Smallest gap between the two open fingers (segments along +-u from the can centre, out to
    FINGER_OUT_M) and the other cans (centre, radius), m."""
    gaps = []
    for sgn in (1.0, -1.0):
        for o_xy, o_r in others:
            v = np.asarray(o_xy) - c_xy
            t = np.clip(sgn * (v @ u), 0.04, FINGER_OUT_M)          # along the finger
            d = np.linalg.norm(v - sgn * t * u)
            gaps.append(d - o_r - FINGER_HALF_W)
    return min(gaps) if gaps else np.inf


def symmetric_gt(scene: SortScene, robot: SimRobot, ik, avoid_neighbours: bool = False):
    """GT position, upright, yaw aligned with the hand's closing axis. With avoid_neighbours
    (ARM step 3 round 2, S3.md) the closing axis is the one nearest the hand's that keeps the open
    fingers AVOID_CLEAR_M from the other unsorted cans (GT positions, as for the target), or the
    one with the largest gap if none does."""
    def est(obs):
        T = scene.gt_object_pose().T_world_obj.copy()
        _, R_hand = ik.fk(robot.q())
        y = R_hand[:, 1].copy()
        y[2] = 0.0
        y /= np.linalg.norm(y)
        if avoid_neighbours:
            c_xy = T[:2, 3]
            others = [(scene.can_pose(j)[:2, 3], scene.cans[j].bound_r) for j in range(len(scene.cans))
                      if j != scene.target and np.linalg.norm(scene.can_pose(j)[:2, 3] - c_xy) < 0.25
                      and scene.can_pose(j)[2, 3] < 0.05]
            phi0 = np.arctan2(y[1], y[0])
            cands = []
            for dphi in np.radians(np.arange(-90, 90, 7.5)):
                u3 = np.array([np.cos(phi0 + dphi), np.sin(phi0 + dphi), 0.0])
                cands.append((closing_axis_clearance(c_xy, u3[:2], others), abs(dphi), u3))
            ok = [c for c in cands if c[0] >= AVOID_CLEAR_M]
            y = min(ok, key=lambda c: c[1])[2] if ok else max(cands, key=lambda c: c[0])[2]
        z = np.array([0.0, 0.0, 1.0])
        T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
        return PoseEstimate(T, 1.0, True, "gt", obs.stamp)
    return est


def classify(scene: SortScene, i: int) -> str:
    p = scene.can_pose(i)[:3, 3]
    for b in scene.bins:
        if np.all(np.abs(p[:2] - np.asarray(b.centre)) < b.inner / 2) and p[2] < b.wall_h:
            return "sorted" if b.name == TARGET_BIN else "wrong_bin"
    if np.all(np.abs(p[:2] - np.asarray(CAN_AREA)) <= CAN_AREA_HALF + 0.02) and p[2] < 0.01:
        return "not_moved"
    return "floor"


def floor_kind(lifted: bool) -> str:
    """"floor" split (docs/arm/S2-S4.md): carried and then lost, or pushed without being lifted."""
    return "dropped" if lifted else "displaced"


class ContactMeter:
    """Evaluation: largest hand-bin and can-bin-rim contact force, N."""

    def __init__(self, scene: SortScene):
        m = scene.model
        self.s = scene
        hand_bodies = {m.body(n).id for n in ("hand", "left_finger", "right_finger")}
        self.hand = {g for g in range(m.ngeom) if m.geom_bodyid[g] in hand_bodies}
        self.bins = {g for g in range(m.ngeom) if m.geom(g).name.startswith("bin_")}
        self.walls = {g for g in self.bins if "_wall_" in m.geom(g).name}
        self.cans = set(scene.can_geoms)
        self.hand_bin_N = 0.0
        self.can_wall_N = 0.0
        self.can_z0 = [float(scene.data.xpos[b, 2]) for b in scene.can_bodies]   # at the start
        self.can_z_max = list(self.can_z0)          # highest can origin (bottom centre) seen
        self._f = np.zeros(6)

    def __call__(self, m, d):
        for i, b in enumerate(self.s.can_bodies):
            self.can_z_max[i] = max(self.can_z_max[i], float(d.xpos[b, 2]))
        for k, c in enumerate(d.contact[:d.ncon]):
            pair = {c.geom1, c.geom2}
            hb = bool(pair & self.hand) and bool(pair & self.bins)
            cw = bool(pair & self.cans) and bool(pair & self.walls)
            if hb or cw:
                mujoco.mj_contactForce(m, d, k, self._f)
                f = abs(float(self._f[0]))
                if hb:
                    self.hand_bin_N = max(self.hand_bin_N, f)
                if cw:
                    self.can_wall_N = max(self.can_wall_N, f)


def run_episode(scene: SortScene, seed: int, order=None, cfg: GraspConfig | None = None,
                max_t_per_can: float = 60.0, frame_hook=None, grip: Grip = STEP1, setup=None,
                avoid_neighbours: bool = False) -> dict:
    """Sort every can of the scene. `frame_hook(scene, ctl, can_index)` (video) runs each tick.
    `setup(robot, ctl, can_index)` (step 3 strategies) runs once per can before its grasp."""
    m = scene.model
    kp0, cone0, en0, ir0 = (float(m.actuator_gainprm[variants.GRIPPER_ACTUATOR, 0]), m.opt.cone,
                            m.opt.enableflags, m.opt.impratio)
    it0 = m.opt.iterations
    cd0 = [int(m.geom_condim[g]) for g in scene.can_geoms]
    m.opt.noslip_iterations = 0
    scene.reset(seed, "home")
    m.opt.noslip_iterations = NOSLIP
    variants.set_gripper_gain(scene, grip.kp)
    m.opt.cone = _CONE[grip.cone]
    if grip.multiccd:
        m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD
    m.opt.impratio = grip.impratio
    if grip.iterations is not None:
        m.opt.iterations = grip.iterations
    for g in scene.can_geoms:
        m.geom_condim[g] = grip.can_condim
    try:
        robot = SimRobot(scene)
        robot.open_fingers_now()
        meter = ContactMeter(scene)
        robot.hooks.append(meter)
        tb = scene.bin(TARGET_BIN)
        order = list(range(len(scene.cans))) if order is None else list(order)
        t0, w0 = robot.time, time.perf_counter()
        per_can = []
        for k, i in enumerate(order):
            scene.select(i)
            c = scene.cans[i]
            gc = GraspConfig(object_top=c.height) if cfg is None else cfg
            ctl = PoseGrasp(robot, None, gc)
            ctl.estimate = symmetric_gt(scene, robot, ctl.ik, avoid_neighbours)
            ctl.place_xy = np.asarray(tb.centre) + np.asarray(SLOT_OFFSETS[k])
            if frame_hook is not None:
                ctl.tick_hooks.append(lambda cc, i=i: frame_hook(scene, cc, i))
            if setup is not None:
                setup(robot, ctl, i)
            ts = robot.time
            final = ctl.run(max_t_per_can)
            fails = [e["why"] for e in ctl.events if e["kind"] == "failure"]
            per_can.append(dict(can=c.name, mass_kg=c.mass, final_state=final, attempts=ctl.attempt + 1,
                                failures="|".join(fails), time_s=robot.time - ts, slot=k))
        robot.hold_current(GraspConfig().open)
        for _ in range(100):                         # 1 s settle, hand open
            robot.tick()
            if frame_hook is not None:
                frame_hook(scene, None, None)
        for row in per_can:
            i = [c.name for c in scene.cans].index(row["can"])
            T = scene.can_pose(i)
            out = classify(scene, i)
            slot = np.asarray(tb.centre) + np.asarray(SLOT_OFFSETS[row["slot"]])
            lifted = meter.can_z_max[i] - meter.can_z0[i] > LIFTED_M
            row.update(outcome=out, score=SCORE[out], lifted=lifted,
                       floor_kind=floor_kind(lifted) if out == "floor" else "", tilt_deg=float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))),
                       slot_err_mm=1e3 * float(np.linalg.norm(T[:2, 3] - slot)),
                       final_xyz=np.round(T[:3, 3], 4).tolist())
        unstable = bool(scene.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        return dict(seed=seed, cans=per_can, score=sum(r["score"] for r in per_can),
                    n_sorted=sum(r["outcome"] == "sorted" for r in per_can),
                    time_s=robot.time - t0, wall_s=time.perf_counter() - w0, sim_unstable=unstable,
                    hand_bin_max_N=meter.hand_bin_N, can_wall_max_N=meter.can_wall_N)
    finally:
        m.opt.noslip_iterations = 0
        variants.set_gripper_gain(scene, kp0)
        m.opt.cone, m.opt.enableflags, m.opt.impratio, m.opt.iterations = cone0, en0, ir0, it0
        for g, c in zip(scene.can_geoms, cd0):
            m.geom_condim[g] = c
