"""ARM-style step 5 (docs/arm/S5.md): mixed objects, two bins, a sorting rule.

Objects (two of each): cans (one empty, one full), plastic bottles, cartons, cubes. Rule: cans go
to the green bin, bottles and cartons to the blue bin, cubes stay where they are (not recyclable).
The object class comes from the GT label; the grip of every picked object comes from the robot's
own weighing (S3b `early_max_tare`), so the crush limit on the empty can stays in play. Poses are
GT (perception is step 5d). Control sees SimRobot and a PoseEstimate; evaluation reads MjData.
"""
import time

import mujoco
import numpy as np

from ..grasp import GraspConfig, PoseGrasp
from ..sim import variants
from ..sim.robot import SimRobot
from ..sim.sort_scene import Can, SortScene
from ..types import PoseEstimate
from . import crush
from .sort import _CONE, LIFTED_M, NOSLIP, SLOT_OFFSETS, STRONG, ContactMeter, symmetric_gt

# sizes and masses are our choice, not measured objects
EMPTY, FULL = (0.75, 0.75, 0.78, 1.0), (0.85, 0.15, 0.15, 1.0)
OBJECTS = (
    Can("can_empty", 0.015, rgba=EMPTY),
    Can("can_full", 0.35, rgba=FULL),
    Can("bottle_a", 0.025, radius=0.030, height=0.200, rgba=(0.55, 0.80, 0.95, 1.0), kind="bottle"),
    Can("bottle_b", 0.025, radius=0.030, height=0.200, rgba=(0.55, 0.80, 0.95, 1.0), kind="bottle"),
    Can("carton_a", 0.030, radius=0.020, height=0.100, half_x=0.030, rgba=(0.95, 0.90, 0.75, 1.0),
        shape="box", kind="carton"),
    Can("carton_b", 0.030, radius=0.020, height=0.100, half_x=0.030, rgba=(0.95, 0.90, 0.75, 1.0),
        shape="box", kind="carton"),
    Can("cube_a", 0.100, radius=0.025, height=0.050, half_x=0.025, rgba=(0.35, 0.35, 0.38, 1.0),
        shape="box", kind="cube"),
    Can("cube_b", 0.100, radius=0.025, height=0.050, half_x=0.025, rgba=(0.35, 0.35, 0.38, 1.0),
        shape="box", kind="cube"),
)
RULE = {"can": "bin_green", "bottle": "bin_blue", "carton": "bin_blue", "cube": None}
# start area: x 0.42-0.72 m, y +-0.13 m (bins' inner edges at y +-0.20; a vertical hand reaches z 0.40 m up to x 0.72)
AREA = ((0.57, 0.00), (0.15, 0.13))
MIN_GAP = 0.03            # m between bounding circles, as step 1
# approach and lift clear the tallest object in the scene (exploration seeds 9000-9003: with step 1's
# 0.10 / 0.15 m the hand, moving to the next object, and a carried object knocked the 200 mm bottles over)
CLEAR_FINGERS_M = 0.06    # m: TCP above the tallest object top when above an object
CLEAR_CARRIED_M = 0.03    # m: carried object's bottom above the tallest object top
RELEASE_CLEAR_M = 0.02   # m: palm above the tallest object already in the bin at release
MOVED_M = 0.02            # m: an object this far from its start has been moved
SCORE = {"sorted": 10, "wrong_bin": -10, "crushed": -10, "floor": -5, "not_moved": 0,
         "stayed": 0, "disturbed": -5}


def make_scene(cfg=None, objects=OBJECTS, area=AREA, min_gap=MIN_GAP) -> SortScene:
    s = SortScene(cfg, cans=objects, area=area, min_gap=min_gap)
    s.sequential = True
    return s


def box_gt(scene: SortScene):
    """GT pose of a box: its y axis (the short side) is the closing axis; grasp_frame picks the sign."""
    def est(obs):
        return PoseEstimate(scene.gt_object_pose().T_world_obj.copy(), 1.0, True, "gt", obs.stamp)
    return est


def where(scene: SortScene, i: int, start_xy) -> str:
    p = scene.can_pose(i)[:3, 3]
    for b in scene.bins:
        if np.all(np.abs(p[:2] - np.asarray(b.centre)) < b.inner / 2) and p[2] < b.wall_h:
            return b.name
    if np.linalg.norm(p[:2] - start_xy) < MOVED_M and p[2] < 0.01:
        return "not_moved"
    return "floor"


def pick_order(scene: SortScene) -> list[int]:
    """Objects the rule sends to a bin, tallest first, then nearest to the robot base. Tallest
    first: the palm (a capsule 0.20 m long along the closing axis) sits 3 mm above the target's
    top, so a taller neighbour still on the floor gets hit (exploration seeds 9002, 9019)."""
    todo = [i for i, c in enumerate(scene.cans) if RULE[c.kind] is not None]
    return sorted(todo, key=lambda i: (-scene.cans[i].height, float(np.linalg.norm(scene.can_pose(i)[:2, 3]))))


def release_base(scene: SortScene, i: int, bin_name: str, start) -> float | None:
    """Base height to release object i at, or None to lower it onto the bin floor (contact mode).
    If the bin already holds an object whose top is above where the palm would be, release from
    above it (exploration seeds 9002, 9005: cartons lowered next to standing bottles hit them)."""
    c = scene.cans[i]
    inside = [j for j in range(len(scene.cans)) if j != i and where(scene, j, start[j]) == bin_name]
    if not inside:
        return None
    top = max(float(scene.can_pose(j)[2, 3]) + scene.cans[j].height for j in inside)
    palm_at_floor = scene.bin(bin_name).wall_t + c.height + crush.EVAL_CLEARANCE
    if top + RELEASE_CLEAR_M <= palm_at_floor:
        return None
    return top + RELEASE_CLEAR_M - c.height - crush.EVAL_CLEARANCE


# grip strategy per object type (crush.make_setup names). Cans: the S3b weighing strategy (crush
# limit on the empty can). Other types: chosen on exploration seeds, see docs/arm/S5.md.
GRIP_BY_KIND = {"can": "early_max_tare", "bottle": "fixed_gentle", "carton": "fixed_gentle"}


def run_mixed_episode(scene: SortScene, seed: int, mu: float = 1.0, grip_by_kind: dict | None = None,
                      task: crush.CrushTask = crush.CrushTask(), max_t_per_obj: float = 60.0,
                      frame_hook=None, order_fn=None) -> dict:
    """order_fn(scene, order) -> order: optional change of the pick order (diagnosis only)."""
    m = scene.model
    kp0, cone0, en0 = float(m.actuator_gainprm[variants.GRIPPER_ACTUATOR, 0]), m.opt.cone, m.opt.enableflags
    cd0 = [int(m.geom_condim[g]) for g in scene.can_geoms]
    m.opt.noslip_iterations = 0
    scene.reset(seed, "home")
    scene.set_can_friction(mu)
    m.opt.noslip_iterations = NOSLIP
    g = STRONG
    variants.set_gripper_gain(scene, g.kp)
    m.opt.cone = _CONE[g.cone]
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD
    for gg in scene.can_geoms:
        m.geom_condim[gg] = g.can_condim
    try:
        robot = SimRobot(scene)
        robot.open_fingers_now()
        meter = ContactMeter(scene)
        robot.hooks.append(meter)
        pads = crush.PadForceMeter(scene)
        robot.hooks.append(pads)
        log: dict = {}
        gbk = dict(GRIP_BY_KIND, **(grip_by_kind or {}))
        setups = {st: crush.make_setup(st, task, scene, seed, mu, log) for st in set(gbk.values())}
        start = [scene.can_pose(i)[:2, 3].copy() for i in range(len(scene.cans))]
        order = pick_order(scene)
        if order_fn is not None:
            order = list(order_fn(scene, order))
        slots = {b.name: 0 for b in scene.bins}
        t0, w0 = robot.time, time.perf_counter()
        rows = {}
        for i in order:
            scene.select(i)
            c = scene.cans[i]
            target = RULE[c.kind]
            ctl = PoseGrasp(robot, None, GraspConfig(object_top=c.height))
            ctl.cfg.palm_clearance = crush.EVAL_CLEARANCE          # S3 setting B
            ctl.grasp_height = ctl.cfg.object_top + ctl.cfg.palm_clearance - ctl.ik.palm_to_tcp
            tops = [float(scene.can_pose(j)[2, 3]) + scene.cans[j].height for j in range(len(scene.cans)) if j != i]
            h = max(tops) if tops else 0.0
            tcp_z = float(scene.can_pose(i)[2, 3]) + ctl.grasp_height
            ctl.cfg.approach = max(ctl.cfg.approach, h + CLEAR_FINGERS_M - tcp_z)
            ctl.cfg.lift = max(ctl.cfg.lift, h + CLEAR_CARRIED_M)
            ctl.estimate = box_gt(scene) if c.shape == "box" else symmetric_gt(scene, robot, ctl.ik, True)
            ctl.place_xy = np.asarray(scene.bin(target).centre) + np.asarray(SLOT_OFFSETS[slots[target] % 4])
            slots[target] += 1
            rb = release_base(scene, i, target, start)
            if rb is not None:
                ctl.cfg.place_mode, ctl.cfg.place_base = "height", rb
            setups[gbk[c.kind]](robot, ctl, i)
            slip = crush.SlipLog(scene, i, pads)
            ctl.tick_hooks.append(slip)
            if frame_hook is not None:
                ctl.tick_hooks.append(lambda cc, i=i: frame_hook(scene, cc, i))
            ts = robot.time
            final = ctl.run(max_t_per_obj)
            fails = [e["why"] for e in ctl.events if e["kind"] == "failure"]
            rows[i] = dict(grip_strategy=gbk[c.kind], final_state=final, attempts=ctl.attempt + 1, failures="|".join(fails),
                           time_s=robot.time - ts, pick_rank=order.index(i),
                           release_base_m=rb, **slip.fields(),
                           **{k: v for k, v in log.get(i, {}).items() if np.isscalar(v) or v is None})
        robot.hold_current(GraspConfig().open)
        for _ in range(100):
            robot.tick()
            if frame_hook is not None:
                frame_hook(scene, None, None)
        out_rows = []
        for i, c in enumerate(scene.cans):
            w = where(scene, i, start[i])
            want = RULE[c.kind]
            lifted = meter.can_z_max[i] - meter.can_z0[i] > LIFTED_M
            crushable = c.kind == "can" and c.mass < crush.M_CRUSHABLE
            crushed = bool(crushable and pads.f_max[i] > task.f_crush)
            if want is None:
                out = "stayed" if w == "not_moved" else ("wrong_bin" if w.startswith("bin_") else "disturbed")
            elif crushed:
                out = "crushed"
            elif w.startswith("bin_"):
                out = "sorted" if w == want else "wrong_bin"
            else:
                out = w
            T = scene.can_pose(i)
            out_rows.append(dict(obj=c.name, kind=c.kind, mass_kg=c.mass, target=want or "", where=w,
                                 outcome=out, score=SCORE[out], lifted=lifted, crushed=crushed,
                                 floor_kind=("dropped" if lifted else "displaced") if w == "floor" else "",
                                 f_pad_max_N=round(pads.f_max[i], 2),
                                 tilt_deg=round(float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))), 1),
                                 moved_mm=round(1e3 * float(np.linalg.norm(T[:2, 3] - start[i])), 1),
                                 **rows.get(i, {})))
        unstable = bool(scene.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        return dict(seed=seed, mu=mu, objects=out_rows, score=sum(r["score"] for r in out_rows),
                    n_sorted=sum(r["outcome"] == "sorted" for r in out_rows), n_pick=len(order),
                    time_s=robot.time - t0, wall_s=time.perf_counter() - w0, sim_unstable=unstable,
                    hand_bin_max_N=meter.hand_bin_N, obj_wall_max_N=meter.can_wall_N)
    finally:
        m.opt.noslip_iterations = 0
        scene.set_can_friction(1.0)
        variants.set_gripper_gain(scene, kp0)
        m.opt.cone, m.opt.enableflags = cone0, en0
        for gg, c in zip(scene.can_geoms, cd0):
            m.geom_condim[gg] = c
