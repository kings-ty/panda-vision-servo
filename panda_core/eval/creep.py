"""B1 stage 2: creep of a held object without noslip (docs/track-b/B1.md).

hold_trial: grasp with the A4 machine (pose_gt) until the lift hold, then keep the arm and the
grip command fixed for `hold_s` and measure how fast the object moves down the fingers.
onset_trial: the same hold, then a downward force on the object (a test rig, evaluation side)
that grows slowly; slip onset is where the slide speed first exceeds a threshold. The ratio of
tangential to normal finger force at onset is compared with the set friction coefficient.

Solver settings are applied after the scene has settled (reset uses the defaults, so each
seed's object pose is the same as in A1–A4), and before the robot is built, so a different
timestep keeps the 10 ms control period.
"""
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from ..grasp import GraspConfig, PoseGrasp
from ..sim import SimScene, variants
from ..sim.robot import SimRobot
from ..types import PoseEstimate


@dataclass(frozen=True)
class Solver:
    name: str
    cone: str = "pyramidal"        # or "elliptic"
    impratio: float = 1.0
    noslip: int = 0
    timestep: float = 0.005
    solref_tc: float | None = None  # contact time constant on object and finger geoms; None = as loaded

    def apply(self, scene: SimScene) -> None:
        m = scene.model
        m.opt.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
                      "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[self.cone]
        m.opt.impratio = self.impratio
        m.opt.noslip_iterations = self.noslip
        m.opt.timestep = self.timestep
        if self.solref_tc is not None:
            for g in contact_geoms(scene):
                m.geom_solref[g, 0] = self.solref_tc


def contact_geoms(scene):
    m = scene.model
    fingers = {m.body("left_finger").id, m.body("right_finger").id}
    return [g for g in range(m.ngeom)
            if m.geom_bodyid[g] in fingers | {scene.object_body} and m.geom_contype[g]]


class _Meter:
    """Evaluation side (sees MjData): object height in the hand frame, finger contact forces."""

    def __init__(self, scene):
        m = scene.model
        self.s, self.m, self.d = scene, m, scene.data
        self.fingers = {m.body("left_finger").id, m.body("right_finger").id}
        self.hand = m.body("hand").id
        self.f6 = np.zeros(6)

    def rel_z(self) -> float:
        d = self.d
        R = d.xmat[self.hand].reshape(3, 3)
        return float((R.T @ (d.xpos[self.s.object_body] - d.xpos[self.hand]))[2])   # + = lower in hand

    def forces(self) -> tuple[float, float]:
        """(normal, tangential) force summed over finger-object contacts, N."""
        m, d = self.m, self.d
        fn = ft = 0.0
        for i, c in enumerate(d.contact[:d.ncon]):
            bs = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
            if self.s.object_body in bs and bs & self.fingers:
                mujoco.mj_contactForce(m, d, i, self.f6)
                fn += abs(self.f6[0])
                ft += float(np.hypot(self.f6[1], self.f6[2]))
        return fn, ft


def _grasp_to_hold(scene, seed, mass, kp, solver, grip=0.0):
    variants.set_object_mass(scene, mass)
    variants.set_gripper_gain(scene, kp)
    scene.model.opt.noslip_iterations = 0
    scene.reset(seed, "home")
    solver.apply(scene)
    robot = SimRobot(scene)
    robot.open_fingers_now()
    est = lambda obs: PoseEstimate(scene.gt_object_pose().T_world_obj, 1.0, True, "gt", obs.stamp)
    ctl = PoseGrasp(robot, est, GraspConfig(closed=grip))
    meter = _Meter(scene)
    marks = {}
    ctl.start()
    for _ in range(4000):                                 # 40 s of control ticks
        if _unstable(scene):
            ctl.state = "UNSTABLE"
            break
        if ctl.state not in marks:
            marks[ctl.state] = meter.rel_z()
        if ctl.state == "LIFT_SETTLE" and robot.time - ctl._t0 >= 0.45:
            break
        if not ctl.step():
            break
    return robot, ctl, meter, marks


def _unstable(scene) -> bool:
    """MuJoCo resets MjData (time back to 0) on a bad acceleration; it counts the warning."""
    return scene.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0


def _restore(scene, s0):
    m = scene.model
    m.opt.cone, m.opt.impratio, m.opt.noslip_iterations, m.opt.timestep = s0[:4]
    for g, v in s0[4].items():
        m.geom_solref[g] = v


def _save(scene):
    m = scene.model
    return (m.opt.cone, m.opt.impratio, m.opt.noslip_iterations, m.opt.timestep,
            {g: m.geom_solref[g].copy() for g in contact_geoms(scene)})


def hold_trial(scene, seed, mass, kp, solver, hold_s=5.0, grip=0.0) -> dict:
    s0 = _save(scene)
    try:
        robot, ctl, meter, marks = _grasp_to_hold(scene, seed, mass, kp, solver, grip)
        row = dict(seed=seed, mass_kg=mass, gripper_kp=kp, grip_target=grip, **asdict(solver),
                   reached_hold=ctl.state == "LIFT_SETTLE")
        if not row["reached_hold"]:
            row["failed_state"] = ctl.state
            return row
        # slide during the lift (stage-1 pre-check 2): end of SETTLE to the hold
        row["slide_lift_mm"] = 1e3 * (meter.rel_z() - marks.get("LIFT", meter.rel_z()))
        q, g = robot.q(), ctl._seg.grip1
        z, fn, ft = [], [], []
        for _ in range(round(hold_s / 0.01)):
            robot.command(q, g)
            robot.tick()
            if _unstable(scene):
                row["failed_state"] = "UNSTABLE"
                return row
            z.append(meter.rel_z())
            n_, t_ = meter.forces()
            fn.append(n_)
            ft.append(t_)
        z = np.array(z)
        t = 0.01 * np.arange(1, len(z) + 1)
        late = t >= 1.0                                  # skip the first second of settling
        held = fn[-1] > 0
        row.update(held_at_end=bool(held),
                   creep_mm_s=1e3 * float(np.polyfit(t[late], z[late], 1)[0]) if held else None,
                   slide_hold_mm=1e3 * float(z[-1] - z[0]),
                   normal_N=float(np.mean(fn[-100:])), tangential_N=float(np.mean(ft[-100:])),
                   ft_over_fn=float(np.mean(ft[-100:]) / max(np.mean(fn[-100:]), 1e-9)))
        return row
    finally:
        _restore(scene, s0)


def onset_trial(scene, seed, mass, kp, solver, rate_N_s=2.0, f_max=60.0, slip_mm=1.0,
                settle_s=1.0) -> dict:
    """After settle_s with the command fixed, a downward rig force on the object grows at
    rate_N_s. Onset: the object has moved slip_mm down the fingers since loading began. The
    hold-start bounce (about 0.6 mm, decays in about 0.5 s) is why a speed test is not used.
    Reports the forces when loading began, at onset, and the tick before onset."""
    s0 = _save(scene)
    try:
        robot, ctl, meter, _ = _grasp_to_hold(scene, seed, mass, kp, solver)
        row = dict(seed=seed, mass_kg=mass, gripper_kp=kp, **asdict(solver),
                   reached_hold=ctl.state == "LIFT_SETTLE", onset=False)
        if not row["reached_hold"]:
            row["failed_state"] = ctl.state
            return row
        q, g = robot.q(), ctl._seg.grip1
        d, b = scene.data, scene.object_body
        for _ in range(round(settle_s / 0.01)):
            robot.command(q, g)
            robot.tick()
        fn0, ft0 = meter.forces()
        row.update(held_before_load=fn0 > 0, normal_before_N=fn0, tangential_before_N=ft0)
        if fn0 <= 0:
            return row
        z0, f, prev = meter.rel_z(), 0.0, (0.0, fn0, ft0)
        while f < f_max:
            f += rate_N_s * 0.01
            d.xfrc_applied[b, 2] = -f
            robot.command(q, g)
            robot.tick()
            if _unstable(scene):
                row["failed_state"] = "UNSTABLE"
                return row
            fn, ft = meter.forces()
            if 1e3 * (meter.rel_z() - z0) > slip_mm:
                f_on, fn_on, ft_on = prev                 # last tick before the threshold
                w = mass * 9.81 + f_on
                row.update(onset=True, rig_force_N=f_on, load_N=w, normal_N=fn_on,
                           tangential_N=ft_on, ft_over_fn=ft_on / max(fn_on, 1e-9),
                           load_over_fn=w / max(fn_on, 1e-9))
                break
            prev = (f, fn, ft)
        return row
    finally:
        scene.data.xfrc_applied[:] = 0
        _restore(scene, s0)
