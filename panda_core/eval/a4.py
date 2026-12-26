"""A4 evaluation: the pose grasp and the original HSV servo on the same seed scenes.

Ground truth is used here, to judge, and nowhere in the control path (docs/track-a/A4.md).
"""
import dataclasses
import math
import time

import mujoco
import numpy as np

from ..control.ik import hand_mesh_vertices
from ..grasp import GraspConfig, PoseGrasp
from ..perception.model import load_reference
from ..perception.pose import PoseConfig, PoseEstimator
from ..sim.robot import SimRobot
from ..sim.scene import ARM_POSES, SimScene
from ..types import PoseEstimate
from . import conditions
from .harness import AXES, Level, wilson

METHODS = ("pose_perception", "pose_gt", "hsv_servo", "hsv_servo_gravcomp", "pose_perception_recovery")
RECOVERY_OFFSET = 0.12     # m along the object's width, first attempt only (A4.md: 90 mm grazed it)
NEAR = 0.05                # m: the slow zone (TCP to object before closing; object to table)
# MuJoCo's soft contacts let a held object creep down the fingers at ~4 mm/s (A4 extension); extra
# frictional iterations remove it. Switched on after the scene has settled (so scenes match A1-A3)
# and off again at the end of the episode. The Docker ROS check runs with 0, like sim_node.
NOSLIP = 5

# A3 axes in closed loop (A4 extension). Depth noise and the observation pose do not apply to the HSV
# servo (no depth; it chooses its own views), the GT pose ignores noise and occlusion.
EXT_AXES = {
    "position": AXES["position"],
    "depth_noise": [lv for lv in AXES["depth_noise"] if lv.label != "0"],
    "occlusion": [lv for lv in AXES["occlusion"] if lv.label != "0"],
    "observe_pose": [lv for lv in AXES["distance"] if lv.label != "home"],
}
EXT_METHODS = {
    "baseline": ("pose_perception", "pose_gt", "hsv_servo"),
    "position": ("pose_perception", "pose_gt", "hsv_servo"),
    "depth_noise": ("pose_perception",),
    "occlusion": ("pose_perception", "hsv_servo"),
    "observe_pose": ("pose_perception", "pose_gt"),
}

# state -> phase, per controller
POSE_PHASE = {"CLOSE": "grasp", "SETTLE": "grasp", "CHECK_CLOSE": "grasp", "LIFT": "lift",
              "LIFT_SETTLE": "lift", "CHECK_LIFT": "lift", "TRANSPORT": "transport",
              "PLACE": "place", "PLACE_GUARDED": "place", "RELEASE": "release", "RETREAT": "retreat", "DONE": "done",
              "FAILED": "done"}
HSV_PHASE = {"GRASP": "grasp", "LIFT": "lift", "MOVE": "transport", "PLACE": "place",
             "RELEASE": "release", "RETREAT": "retreat", "DONE": "done", "FAILED": "done"}


class Monitor:
    """Evaluation hook on every mj_step: contacts, speeds, the object. Sees MjData."""

    def __init__(self, scene: SimScene, tcp_in_hand: np.ndarray, phase_of, state_of=lambda: ""):
        m = scene.model
        self.s, self.m, self.phase_of, self.state_of = scene, m, phase_of, state_of
        self.box = scene.object_body
        self.box_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.box}
        skip = {0, self.box, m.body("mocap_target").id}
        self.robot_bodies = {b for b in range(m.nbody) if b not in skip}
        self.fingers = {m.body("left_finger").id, m.body("right_finger").id}
        self.hand = m.body("hand").id
        self.tcp_in_hand = tcp_in_hand
        g = scene.object_geom
        a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        V = m.mesh_vert[a:a + n] @ R.reshape(3, 3).T + m.geom_pos[g]      # object body frame
        self.lo, self.hi = V.min(0), V.max(0)
        self.corners = np.array([[x, y, z] for x in (self.lo[0], self.hi[0])
                                 for y in (self.lo[1], self.hi[1]) for z in (self.lo[2], self.hi[2])])
        self.verts = V[np.random.default_rng(0).choice(len(V), min(4000, len(V)), replace=False)]
        # The hand body has no collision with the object in this model (A4 extension), so palm
        # penetration is measured geometrically: hand mesh vertices inside the object's box.
        self.hand_verts = hand_mesh_vertices(m)
        self.hand_radius = float(np.linalg.norm(self.hand_verts, axis=1).max())
        self.box_centre, self.box_half = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        self.floor = scene.floor_geom
        d = scene.data
        self.z0 = float(d.xpos[self.box][2])
        self.zaxis0 = d.xmat[self.box].reshape(3, 3)[:, 2].copy()
        self.prev_tcp = None
        self.prev_phase = None
        self.prev_time = float(d.time)
        self.warn0 = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self.f6 = np.zeros(6)
        self.r = dict(collision_before_close=False, peak_force_approach_N=0.0, peak_force_N=0.0,
                      vmax_near_approach=0.0, vmax_near_place=0.0, vmax_far=0.0,
                      lift_dz_mm=None, held_after_lift=None, held_at_release=None,
                      rotation_in_grip_deg=None, collision_state="", sim_unstable=False,
                      palm_penetration_mm=0.0, palm_penetration_state="",
                      table_force_place_N=0.0, table_force_at_release_N=None)

    def _held(self, d) -> bool:
        touch = set()
        for c in d.contact[:d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.box_geoms and self.m.geom_bodyid[b] in self.fingers:
                    touch.add(self.m.geom_bodyid[b])
        return touch == self.fingers

    def __call__(self, m, d):
        # MuJoCo resets the data itself when accelerations blow up (A4: seed 5077, hsv_servo_gravcomp
        # after a 397 N collision); time then jumps back and the arm teleports. Flag the row.
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > self.warn0 or d.time < self.prev_time:
            self.r["sim_unstable"] = True
        self.prev_time = float(d.time)
        if self.r["sim_unstable"]:
            return
        phase = self.phase_of()
        # contacts robot-object
        f = 0.0
        for i, c in enumerate(d.contact[:d.ncon]):
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.box_geoms and m.geom_bodyid[b] in self.robot_bodies:
                    mujoco.mj_contactForce(m, d, i, self.f6)
                    f += abs(self.f6[0])
                    break
        self.r["peak_force_N"] = max(self.r["peak_force_N"], f)
        self._palm(d)
        if phase in ("place", "release"):
            ft = 0.0
            for i, c in enumerate(d.contact[:d.ncon]):
                if self.floor in (c.geom1, c.geom2) and ({c.geom1, c.geom2} & self.box_geoms):
                    mujoco.mj_contactForce(m, d, i, self.f6)
                    ft += abs(self.f6[0])
            self.r["table_force_place_N"] = max(self.r["table_force_place_N"], ft)
            if phase == "release" and self.r["table_force_at_release_N"] is None:
                self.r["table_force_at_release_N"] = ft
        if phase == "approach" and f > 0:
            if not self.r["collision_before_close"]:
                self.r["collision_state"] = self.state_of()
            self.r["collision_before_close"] = True
            self.r["peak_force_approach_N"] = max(self.r["peak_force_approach_N"], f)
        # TCP speed, by zone
        R = d.xmat[self.hand].reshape(3, 3)
        tcp = d.xpos[self.hand] + R @ self.tcp_in_hand
        if self.prev_tcp is not None:
            v = float(np.linalg.norm(tcp - self.prev_tcp) / m.opt.timestep)
            Ro, po = d.xmat[self.box].reshape(3, 3), d.xpos[self.box]
            if phase == "approach":
                local = Ro.T @ (tcp - po)
                dist = float(np.linalg.norm(local - np.clip(local, self.lo, self.hi)))
                zone = "vmax_near_approach" if dist < NEAR else "vmax_far"
            elif phase in ("place", "transport"):
                low = float(np.min((self.corners @ Ro.T + po)[:, 2]))
                zone = "vmax_near_place" if low < NEAR else "vmax_far"
            elif phase in ("grasp", "lift", "release", "retreat"):
                zone = "vmax_near_approach" if phase in ("grasp", "lift") else "vmax_near_place"
            else:
                zone = "vmax_far"
            self.r[zone] = max(self.r[zone], v)
        self.prev_tcp = tcp.copy()
        # events at phase changes
        if phase != self.prev_phase:
            if self.prev_phase == "lift":
                self.r["lift_dz_mm"] = 1e3 * (float(d.xpos[self.box][2]) - self.z0)
                self.r["held_after_lift"] = self._held(d)
            if phase == "place":      # end of transport, before the object nears the table
                z = d.xmat[self.box].reshape(3, 3)[:, 2]
                self.r["rotation_in_grip_deg"] = math.degrees(math.acos(min(1.0, float(z @ self.zaxis0))))
            if phase == "release":
                self.r["held_at_release"] = self._held(d)
            self.prev_phase = phase

    def _palm(self, d) -> None:
        Rh, ph = d.xmat[self.hand].reshape(3, 3), d.xpos[self.hand]
        Ro, po = d.xmat[self.box].reshape(3, 3), d.xpos[self.box]
        c = Ro.T @ (ph - po) - self.box_centre
        if np.any(np.abs(c) > self.box_half + self.hand_radius):
            return
        W = (self.hand_verts @ Rh.T + (ph - po)) @ Ro - self.box_centre   # object box frame
        depth = np.min(self.box_half - np.abs(W), axis=1)                   # > 0: inside
        dmax = float(depth.max())
        if dmax > 0 and 1e3 * dmax > self.r["palm_penetration_mm"]:
            self.r["palm_penetration_mm"] = 1e3 * dmax
            self.r["palm_penetration_state"] = self.state_of()

    def finish(self, place_xy) -> dict:
        d = self.s.data
        Ro, po = d.xmat[self.box].reshape(3, 3), d.xpos[self.box]
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.box, v, 0)
        r = dict(self.r)
        r["obj_lowest_z_mm"] = 1e3 * float(np.min((self.verts @ Ro.T + po)[:, 2]))
        r["obj_speed_mm_s"] = 1e3 * float(np.linalg.norm(v[3:]))
        r["place_err_mm"] = 1e3 * float(np.linalg.norm(po[:2] - place_xy))
        r["grasp_success"] = bool(r["lift_dz_mm"] is not None and r["lift_dz_mm"] > 100
                                  and r["held_after_lift"] and r["held_at_release"])
        resting = r["obj_lowest_z_mm"] < 10 and r["obj_speed_mm_s"] < 10
        r["pnp_success"] = bool(r["grasp_success"] and resting and r["place_err_mm"] <= 50
                                and not r["sim_unstable"])
        r["grasp_success"] = bool(r["grasp_success"] and not r["sim_unstable"])
        return r


def _settle(robot, secs=1.0):
    for _ in range(round(secs / 0.01)):
        robot.tick()


def run_one(scene: SimScene, seed: int, method: str, estimator=None, cfg: GraspConfig | None = None,
            max_t: float = 60.0, level: Level | None = None, noslip: int = NOSLIP,
            setup=None) -> dict:
    """One pick-and-place. `setup(ctl)` (B1) may attach hooks to a pose controller before it runs."""
    r_range0 = scene.cfg.object_r_range
    try:
        if level is not None:
            scene.cfg.object_r_range = level.r_range
        scene.model.opt.noslip_iterations = 0
        scene.reset(seed, "home")
        scene.model.opt.noslip_iterations = noslip
        return _run_one(scene, seed, method, estimator, cfg, max_t, level, setup)
    finally:
        scene.cfg.object_r_range = r_range0
        scene.model.opt.noslip_iterations = 0


def _conditioned(scene, seed, level, log):
    """Observation -> observation with the level's depth noise and occlusion (GT mask: evaluation)."""
    def apply(obs):
        k = len(log)
        out = obs
        if level.sigma or level.dropout:
            out = conditions.depth_noise(out, level.sigma, level.dropout, seed * 10 + k)
        if level.occlusion:
            out, got = conditions.occlude(out, level.occlusion, seed * 10 + k, scene.segmentation())
            log.append(got)
        else:
            log.append(None)
        return out
    return apply


def _run_one(scene, seed, method, estimator, cfg, max_t, level, setup=None) -> dict:
    robot = SimRobot(scene, gravcomp=(method != "hsv_servo"))
    robot.open_fingers_now()
    cfg = cfg or GraspConfig()
    t_start = robot.time
    row = dict(seed=seed, method=method, level=level.label if level is not None else "baseline",
               noslip=int(scene.model.opt.noslip_iterations))
    cond_log = []
    if level is not None and level.arm != "pre_grasp":       # where the grasp is re-estimated
        q_obs = ARM_POSES[level.arm] if isinstance(level.arm, str) else level.arm
        cfg = dataclasses.replace(cfg, observe_joints=[float(x) for x in q_obs])
    t0 = time.perf_counter()
    if method.startswith("pose"):
        if method == "pose_gt":
            est = lambda obs: PoseEstimate(scene.gt_object_pose().T_world_obj, 1.0, True, "gt", obs.stamp)
        else:
            est = estimator.estimate
            if level is not None and (level.sigma or level.dropout or level.occlusion):
                apply = _conditioned(scene, seed, level, cond_log)
                est = lambda obs, f=estimator.estimate: f(apply(obs))
        hook = None
        if method == "pose_perception_recovery":
            def hook(e, attempt):
                if attempt > 0 or not e.valid:
                    return e
                T = e.T_world_obj.copy()
                T[:3, 3] += T[:3, 1] * RECOVERY_OFFSET
                return PoseEstimate(T, e.confidence, e.valid, e.source, e.stamp)
        ctl = PoseGrasp(robot, est, cfg, hook)
        if setup is not None:
            setup(ctl)
        mon = Monitor(scene, ctl.ik.tcp_in_hand,
                      lambda: POSE_PHASE.get(ctl.state, "approach"), lambda: ctl.state)
        robot.hooks.append(mon)
        T_gt = scene.gt_object_pose().T_world_obj
        final = ctl.run(max_t)
        place_xy = ctl.place_xy
        ests = [e for e in ctl.events if e["kind"] in ("estimate_home", "estimate")]
        checks = [e for e in ctl.events if e["kind"] == "check"]
        fails = [e["why"] for e in ctl.events if e["kind"] == "failure"]
        first = next((e for e in ests if e["kind"] == "estimate"), None)
        home = ests[0]
        if first is not None and first["valid"] and home["valid"]:
            row["correction_mm"] = 1e3 * float(np.linalg.norm(np.array(first["T"])[:3, 3] - np.array(home["T"])[:3, 3]))
        if first is not None:
            row["est_pos_err_mm"] = 1e3 * float(np.linalg.norm(np.array(first["T"])[:3, 3] - T_gt[:3, 3]))
            row["est_valid"] = first["valid"]
        row.update(attempts=ctl.attempt + 1, failures="|".join(fails),
                   detected_empty_first=bool(any(c["empty"] and c["attempt"] == 0 for c in checks)),
                   finger_close_mm=1e3 * checks[0]["finger_m"] if checks else None)
    else:
        from .hsv_replay import HsvServo
        ctl = HsvServo(scene, robot)
        if level is not None and level.occlusion:
            def occl(rgb):
                obs = scene.observe()
                out, got = conditions.occlude(obs, level.occlusion, seed, scene.segmentation())
                cond_log.append(got)
                return out.rgb
            ctl.frame_filter = occl
        from ..control import ArmIK
        ik = ArmIK(scene.model)
        place_xy = ik.fk(ctl.module.PLACE)[0][:2]
        mon = Monitor(scene, ik.tcp_in_hand, lambda: HSV_PHASE.get(ctl.state, "approach"),
                      lambda: ctl.state)
        robot.hooks.append(mon)
        final = ctl.run(max_t)
        row.update(attempts=1)
    t_done = robot.time
    robot.hold_current(robot.finger() * 0 + (cfg.open if method.startswith("pose") else 0.04))
    _settle(robot, 1.0)
    row.update(final_state=final, time_s=t_done - t_start, wall_s=time.perf_counter() - t0)
    row.update(mon.finish(place_xy))
    got = [g for g in cond_log if g is not None]
    row["occlusion_achieved_mean"] = float(np.mean(got)) if got else None
    if method == "pose_perception_recovery":
        row["recovery_success"] = bool(row["detected_empty_first"] and row["attempts"] == 2 and row["pnp_success"])
    return row


def run(seeds, methods=METHODS, log=print) -> list[dict]:
    scene = SimScene()
    cfg = PoseConfig()
    estimator = PoseEstimator(cfg, load_reference(cfg.reference, rest=cfg.rest))
    rows = []
    try:
        for seed in seeds:
            for method in methods:
                r = run_one(scene, seed, method, estimator)
                rows.append(r)
                log(f"{seed} {method:26s} {r['final_state']:6s} grasp {r['grasp_success']!s:5s} "
                    f"pnp {r['pnp_success']!s:5s} coll {r['collision_before_close']!s:5s} "
                    f"err {r['place_err_mm']:.0f} mm  t {r['time_s']:.1f} s")
    finally:
        scene.close()
    return rows


def summarise(rows) -> dict:
    out = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == method]
        n = len(rs)
        k_g = sum(r["grasp_success"] for r in rs)
        k_p = sum(r["pnp_success"] for r in rs)
        k_c = sum(r["collision_before_close"] for r in rs)
        ok = [r for r in rs if r["pnp_success"]]
        errs = sorted(r["place_err_mm"] for r in ok)
        times = sorted(r["time_s"] for r in ok)
        m = dict(n=n, grasp_success_rate=k_g / n, grasp_ci95=wilson(k_g, n),
                 pnp_success_rate=k_p / n, pnp_ci95=wilson(k_p, n),
                 collision_rate=k_c / n, collision_ci95=wilson(k_c, n),
                 peak_force_approach_N_max=max(r["peak_force_approach_N"] for r in rs),
                 place_err_mm_median=float(np.median(errs)) if errs else None,
                 place_err_mm_p90=float(np.percentile(errs, 90)) if errs else None,
                 time_s_median=float(np.median(times)) if times else None,
                 vmax_near_approach_max=max(r["vmax_near_approach"] for r in rs),
                 vmax_near_place_max=max(r["vmax_near_place"] for r in rs),
                 vmax_far_max=max(r["vmax_far"] for r in rs),
                 # only trials that held the object: otherwise it is lying where it was (0 deg)
                 rotation_in_grip_deg_median=float(np.median([r["rotation_in_grip_deg"] for r in rs
                                                              if r["grasp_success"]]))
                 if any(r["grasp_success"] for r in rs) else None,
                 final_states={s: sum(r["final_state"] == s for r in rs) for s in ("DONE", "FAILED")},
                 palm_penetration_rate=sum(r["palm_penetration_mm"] > 0 for r in rs) / n,
                 palm_penetration_mm_max=max(r["palm_penetration_mm"] for r in rs),
                 table_force_place_N_median=float(np.median([r["table_force_place_N"] for r in rs])),
                 table_force_place_N_max=max(r["table_force_place_N"] for r in rs),
                 sim_unstable=sum(r["sim_unstable"] for r in rs))
        if method == "pose_perception_recovery":
            k_r = sum(r["recovery_success"] for r in rs)
            m.update(recovery_success_rate=k_r / n, recovery_ci95=wilson(k_r, n),
                     detected_empty_first_rate=sum(r["detected_empty_first"] for r in rs) / n)
        out[method] = m
    return out


def gate(summary: dict) -> dict:
    g = summary.get("pose_gt", {})
    p = summary.get("pose_perception", {})
    return {"c10_gt_pnp_ge_95pct": g.get("pnp_success_rate", 0) >= 0.95,
            "c10_gt_no_collision": g.get("collision_rate", 1) == 0,
            "c10_perception_pnp_ge_90pct": p.get("pnp_success_rate", 0) >= 0.90}


# --- A4 extension -------------------------------------------------------------------------------------
def ext_jobs() -> list[tuple[str, str, str]]:
    """(axis, level label, method). Levels equal to the baseline (tuning box, pre_grasp) are the
    baseline rows, not run twice."""
    jobs = [("baseline", "baseline", m) for m in EXT_METHODS["baseline"]]
    for axis, levels in EXT_AXES.items():
        for lv in levels:
            if lv.label in ("tuning box +-3cm", "pre_grasp"):
                continue
            jobs += [(axis, lv.label, m) for m in EXT_METHODS[axis]]
    return jobs


def ext_level(axis: str, label: str) -> Level | None:
    return None if axis == "baseline" else next(lv for lv in EXT_AXES[axis] if lv.label == label)


def ext_summarise(rows) -> dict:
    out = {}
    for key in dict.fromkeys((r["axis"], r["level"], r["method"]) for r in rows):
        rs = [r for r in rows if (r["axis"], r["level"], r["method"]) == key]
        out["|".join(key)] = summarise(rs)[key[2]]
    return out


def ext_breaking_points(summary: dict, threshold: float = 0.90) -> dict:
    """Per axis and method: the first level (in axis order, baseline first) with pnp < threshold."""
    out = {}
    for axis, levels in EXT_AXES.items():
        for method in EXT_METHODS[axis]:
            seq = [("baseline", summary.get(f"baseline|baseline|{method}"))]
            seq += [(lv.label, summary.get(f"{axis}|{lv.label}|{method}")) for lv in levels
                    if lv.label not in ("tuning box +-3cm", "pre_grasp")]
            # observe_pose: the baseline (pre_grasp) sits between the two halves of the axis
            first = next((lab for lab, s in seq if s is not None and s["pnp_success_rate"] < threshold), None)
            out[f"{axis}|{method}"] = first
    return out


def ext_gate(summary: dict) -> dict:
    p = summary.get("baseline|baseline|pose_perception", {})
    g = summary.get("baseline|baseline|pose_gt", {})
    return {"palm_penetration_zero_pose_perception": p.get("palm_penetration_mm_max", 1) == 0.0,
            "palm_penetration_zero_pose_gt": g.get("palm_penetration_mm_max", 1) == 0.0,
            "perception_pnp_ge_90pct": p.get("pnp_success_rate", 0) >= 0.90,
            "gt_pnp_ge_95pct": g.get("pnp_success_rate", 0) >= 0.95,
            "gt_no_collision": g.get("collision_rate", 1) == 0}
