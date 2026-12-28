"""ARM-style sorting episodes (docs/arm/S1.md): pick every can with the A4 pose grasp and place
it in the green bin; classify where each can ends up; score it.

Control sees only SimRobot and a PoseEstimate. With `pose_gt` the estimate is the can's GT
position. A can is symmetric about its axis, so its yaw is undefined: the estimate takes the yaw
that lines the can's y axis up with the hand's current closing axis (the least wrist turn).
Evaluation hooks read MjData.
"""
import time

import mujoco
import numpy as np

from ..grasp import GraspConfig, PoseGrasp
from ..sim.robot import SimRobot
from ..sim.sort_scene import CAN_AREA, CAN_AREA_HALF, SortScene
from ..types import PoseEstimate

TARGET_BIN = "bin_green"          # every can goes here in step 1
SLOT_OFFSETS = [(-0.04, -0.04), (0.04, 0.04), (-0.04, 0.04), (0.04, -0.04)]   # m, diagonal first
SCORE = {"sorted": 10, "wrong_bin": -10, "floor": -5, "not_moved": 0}
NOSLIP = 5                        # as A4 (eval/a4.py)


def symmetric_gt(scene: SortScene, robot: SimRobot, ik):
    """GT position, upright, yaw aligned with the hand's closing axis."""
    def est(obs):
        T = scene.gt_object_pose().T_world_obj.copy()
        _, R_hand = ik.fk(robot.q())
        y = R_hand[:, 1].copy()
        y[2] = 0.0
        y /= np.linalg.norm(y)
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
        self._f = np.zeros(6)

    def __call__(self, m, d):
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
                max_t_per_can: float = 60.0, frame_hook=None) -> dict:
    """Sort every can of the scene. `frame_hook(scene, ctl, can_index)` (video) runs each tick."""
    scene.model.opt.noslip_iterations = 0
    scene.reset(seed, "home")
    scene.model.opt.noslip_iterations = NOSLIP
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
            ctl.estimate = symmetric_gt(scene, robot, ctl.ik)
            ctl.place_xy = np.asarray(tb.centre) + np.asarray(SLOT_OFFSETS[k])
            if frame_hook is not None:
                ctl.tick_hooks.append(lambda cc, i=i: frame_hook(scene, cc, i))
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
            row.update(outcome=out, score=SCORE[out], tilt_deg=float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))),
                       slot_err_mm=1e3 * float(np.linalg.norm(T[:2, 3] - slot)),
                       final_xyz=np.round(T[:3, 3], 4).tolist())
        unstable = bool(scene.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        return dict(seed=seed, cans=per_can, score=sum(r["score"] for r in per_can),
                    n_sorted=sum(r["outcome"] == "sorted" for r in per_can),
                    time_s=robot.time - t0, wall_s=time.perf_counter() - w0, sim_unstable=unstable,
                    hand_bin_max_N=meter.hand_bin_N, can_wall_max_N=meter.can_wall_N)
    finally:
        scene.model.opt.noslip_iterations = 0
