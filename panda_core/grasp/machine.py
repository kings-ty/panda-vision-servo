"""Pick-and-place from a PoseEstimate, structured like servo_node: states, an entry time, and
cosine moves. Sequence (docs/track-a/A4.md): estimate at home, move to pre_grasp, re-estimate,
above -> descend -> close -> check -> lift -> check -> transport -> place -> release -> retreat.
A failed check (fingers closed on nothing) opens, backs off to pre_grasp, re-estimates and
tries once more.

Inputs are the robot's proprioception, its camera (through `estimate`) and nothing else.
"""
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from ..control import ArmIK, Segment, plan_segment
from ..sim.robot import CONTROL_DT, SimRobot
from ..sim.scene import ARM_POSES
from ..types import Observation, PoseEstimate

# servo_node.PLACE, copied so this package does not import ROS (test_a4_grasp checks it matches)
SERVO_PLACE = [-0.348, 0.723, 0, -1.57, 0, 2.6, 0.695]


@dataclass
class GraspConfig:
    object_top: float = 0.150       # m, object model height (the STL; tested against the mesh)
    palm_clearance: float = 0.010   # m, palm above the object top at the grasp (A4 extension)
    approach: float = 0.10          # m above the grasp point
    lift: float = 0.15              # m
    v_near: float = 0.10            # m/s, TCP: descend, close, lift, place, release, retreat
    v_far: float = 0.50             # m/s, TCP: transit
    t_min: float = 0.5              # s, shortest move
    close_s: float = 1.0
    settle_s: float = 0.5
    release_s: float = 1.0
    open: float = 0.04              # finger_joint1 target, m
    closed: float = 0.0
    empty_finger: float = 0.010     # m: below this after closing, the hand is empty (A4.md)
    place_base: float = 0.005       # m, planned height of the object's base above the table
    place_mode: str = "contact"     # "contact": stop on table contact (A4 extension); "height": go to place_base
    guard_start: float = 0.040      # m, contact mode: planned base height where the slow part starts
    guard_end: float = -0.030       # m, contact mode: target below the table (stopped before)
    v_guard: float = 0.02           # m/s, contact mode: speed of the slow part
    contact_torque: float = 1.5     # Nm, contact mode: |tau_ext - tau_ext at its start|, any joint
    observe_joints: list = field(default_factory=lambda: list(ARM_POSES["pre_grasp"]))
    retreat: float = 0.10           # m
    max_attempts: int = 2           # the first try and one retry
    tare_s: float = 0.0             # B1: hold this long above the object, hand empty (0 = no hold, A4)
    place_joints: list = field(default_factory=lambda: list(SERVO_PLACE))

    def to_dict(self) -> dict:
        return asdict(self)


def grasp_frame(T_obj: np.ndarray, height: float, R_ref: np.ndarray):
    """TCP target: the object-frame point (0, 0, height); hand z down; closing axis (hand y)
    along the object's y axis in the horizontal plane, of the two signs the one nearer R_ref."""
    p = T_obj[:3, :3] @ np.array([0.0, 0.0, height]) + T_obj[:3, 3]
    y = T_obj[:3, 1].copy()
    y[2] = 0.0
    y /= np.linalg.norm(y)
    z = np.array([0.0, 0.0, -1.0])
    cands = [np.column_stack([np.cross(s * y, z), s * y, z]) for s in (1.0, -1.0)]
    R = max(cands, key=lambda Rc: np.trace(R_ref.T @ Rc))
    return p, R


class PoseGrasp:
    def __init__(self, robot: SimRobot, estimate: Callable[[Observation], PoseEstimate],
                 cfg: GraspConfig | None = None,
                 pose_hook: Callable[[PoseEstimate, int], PoseEstimate] | None = None,
                 after_lift: Callable[["PoseGrasp"], float] | None = None):
        self.robot, self.estimate, self.cfg = robot, estimate, cfg or GraspConfig()
        self.pose_hook = pose_hook          # evaluation: perturb the estimate on a given attempt
        # B1: called once the lift check passes; returns the grip target for transport and
        # placing (default: cfg.closed, as in A4)
        self.after_lift = after_lift
        self.tick_hooks: list[Callable[["PoseGrasp"], None]] = []   # B1: called after each step
        # B1 stage 3: a probe with grip(ctl) -> target, .done, .reset(); when set, a PROBE hold
        # follows the lift check, then a REGRIP hold and the lift check again
        self.probe = None
        self.regrip_s = 0.3
        # ARM step 3: if set, a new after_lift grip is reached in a hold of this length (ramped),
        # then a settle, before the transport starts; None = ramped along the transport (A4, B1)
        self.tighten_s = None
        # ARM step 3 round 2: lift_trigger(ctl) -> grip target or None, asked every LIFT tick; a
        # target stops the lift, ramps the grip to it in place (tighten_s, else 0.5 s), settles and
        # lifts again with it. grip_override, if set, replaces the segment's grip until RELEASE.
        self.lift_trigger = None
        self.grip_override = None
        self._triggered = False
        # ARM step 3b (docs/arm/S3b.md): grip_controller(ctl, g_planned) -> grip target or None,
        # asked every tick; a target replaces the planned grip (feedback grip control). None = off.
        self.grip_controller = None
        self._probed = False
        self.ik = ArmIK(robot.model)
        self.place_xy = self.ik.fk(self.cfg.place_joints)[0][:2]
        # TCP height in the object frame: palm `palm_clearance` above the top
        self.grasp_height = self.cfg.object_top + self.cfg.palm_clearance - self.ik.palm_to_tcp
        self.state = "START"
        self.attempt = 0
        self.events: list[dict] = []        # what the controller saw and decided
        self._queue: list[tuple[str, Segment]] = []
        self._seg: Segment | None = None
        self._t0 = 0.0

    # --- bookkeeping ---------------------------------------------------------------------
    def _event(self, kind: str, **kw):
        self.events.append(dict(t=round(self.robot.time, 3), state=self.state, attempt=self.attempt,
                                kind=kind, **kw))

    def _move(self, name, q1, grip1, v, t_min=None):
        q0, g0 = (self._queue[-1][1].q1, self._queue[-1][1].grip1) if self._queue else \
            (self._seg.q1, self._seg.grip1) if self._seg is not None else (self.robot.q(), self.cfg.open)
        self._queue.append((name, plan_segment(self.ik, q0, q1, v, g0, grip1,
                                               self.cfg.t_min if t_min is None else t_min)))

    def _hold(self, name, grip1, secs):
        q0, g0 = (self._queue[-1][1].q1, self._queue[-1][1].grip1) if self._queue else \
            (self._seg.q1, self._seg.grip1)
        self._queue.append((name, Segment(q0, q0, g0, grip1, secs, 0.0)))

    # --- decisions -----------------------------------------------------------------------
    def _observe_and_plan(self):
        est = self.estimate(self.robot.observe())
        if self.pose_hook is not None:
            est = self.pose_hook(est, self.attempt)
        self._event("estimate", valid=bool(est.valid), confidence=float(est.confidence),
                    T=np.round(est.T_world_obj, 6).tolist())
        if not est.valid:
            return self._fail("invalid_pose")
        c = self.cfg
        _, R_now = self.ik.fk(self.robot.q())
        p, R = grasp_frame(est.T_world_obj, self.grasp_height, R_now)
        self._T_est = est.T_world_obj
        up = np.array([0.0, 0.0, 1.0])
        sols = {}
        q = self.robot.q()
        for name, target in (("above", p + c.approach * up), ("grasp", p), ("lift", p + c.lift * up)):
            r = self.ik.solve(target, R, q)
            if not r.converged:
                self._event("ik_failed", target=name, pos_err=r.pos_err, rot_err_deg=r.rot_err_deg)
                return self._fail("ik")
            sols[name] = r.q
            q = r.q
        self._grasp_p, self._grasp_R, self._sols = p, R, sols
        self._probed = False
        self._triggered = False
        self.grip_override = None
        if self.probe is not None:
            self.probe.reset()
        self._move("TO_ABOVE", sols["above"], c.open, c.v_far)
        if c.tare_s > 0:
            self._hold("TARE", c.open, c.tare_s)
        self._move("DESCEND", sols["grasp"], c.open, c.v_near)
        self._hold("CLOSE", c.closed, c.close_s)
        self._hold("SETTLE", c.closed, c.settle_s)
        self._queue.append(("CHECK_CLOSE", None))

    def _plan_after_lift_check(self):
        c = self.cfg
        up = np.array([0.0, 0.0, 1.0])
        z_lift = self._grasp_p[2] + c.lift
        z_place = c.place_base + (self._grasp_p[2] - self._T_est[2, 3])   # table at z = 0
        q = self._sols["lift"]
        sols = {}
        targets = [("above_place", np.r_[self.place_xy, z_lift]),
                   ("place", np.r_[self.place_xy, z_place]),
                   ("retreat", np.r_[self.place_xy, z_place + c.retreat])]
        if c.place_mode == "contact":
            off = self._grasp_p[2] - self._T_est[2, 3]
            targets = [targets[0], ("place", np.r_[self.place_xy, c.guard_start + off]),
                       ("guard", np.r_[self.place_xy, c.guard_end + off]), targets[2]]
        for name, target in targets:
            r = self.ik.solve(target, self._grasp_R, q)
            if not r.converged:
                self._event("ik_failed", target=name, pos_err=r.pos_err, rot_err_deg=r.rot_err_deg)
                return self._fail("ik", retry=False)
            sols[name] = r.q
            q = r.q
        grip = c.closed
        if self.after_lift is not None:
            grip = float(self.after_lift(self))
            self._event("transport_grip", grip=grip)
            if self.tighten_s:
                self._hold("TIGHTEN", grip, self.tighten_s)
                self._hold("TIGHTEN_SETTLE", grip, c.settle_s)
        self._move("TRANSPORT", sols["above_place"], grip, c.v_far)
        self._move("PLACE", sols["place"], grip, c.v_near)
        if c.place_mode == "contact":
            self._move("PLACE_GUARDED", sols["guard"], grip, c.v_guard)
        self._hold("RELEASE", c.open, c.release_s)
        self._move("RETREAT", sols["retreat"], c.open, c.v_near)
        self._queue.append(("DONE", None))

    def _fail(self, why, retry=True):
        self._event("failure", why=why)
        if retry and self.attempt + 1 < self.cfg.max_attempts:
            self.attempt += 1
            c = self.cfg
            cur_q = self._seg.q1 if self._seg is not None else self.robot.q()
            _, R_now = self.ik.fk(cur_q)
            p_now, _ = self.ik.fk(cur_q)
            back = self.ik.solve(p_now + np.array([0, 0, c.approach]), R_now, cur_q)
            self._hold("RECOVER_OPEN", c.open, c.settle_s)
            if back.converged:
                self._move("RECOVER_UP", back.q, c.open, c.v_near)
            self._move("RECOVER_PREGRASP", np.array(c.observe_joints), c.open, c.v_far)
            self._hold("OBSERVE_SETTLE", c.open, c.settle_s)
            self._queue.append(("OBSERVE", None))
        else:
            self._queue = [("FAILED", None)]

    def _check(self, which):
        f = self.robot.finger()
        empty = f < self.cfg.empty_finger
        self._event("check", which=which, finger_m=f, empty=bool(empty))
        if empty:
            self._fail("empty_after_" + which)
        elif which == "close":
            self._move("LIFT", self._sols["lift"], self.cfg.closed, self.cfg.v_near)
            self._hold("LIFT_SETTLE", self.cfg.closed, self.cfg.settle_s)
            self._queue.append(("CHECK_LIFT", None))
        elif self.probe is not None and not self._probed:
            self._probed = True
            self._hold("PROBE", self.cfg.closed, self.probe.max_s)
            self._hold("REGRIP", self.cfg.closed, self.regrip_s)
            self._queue.append(("CHECK_LIFT", None))
        else:
            self._plan_after_lift_check()

    # --- loop ----------------------------------------------------------------------------
    def _next(self):
        while True:
            if not self._queue:
                return
            name, seg = self._queue.pop(0)
            self.state = name
            if seg is not None:
                self._seg, self._t0 = seg, self.robot.time
                self._event("enter", duration=seg.duration, v_limit=seg.v_limit)
                return
            self._event("enter")
            if name == "OBSERVE":
                self._observe_and_plan()
            elif name == "CHECK_CLOSE":
                self._check("close")
            elif name == "CHECK_LIFT":
                self._check("lift")
            elif name in ("DONE", "FAILED"):
                self._queue = []
                return

    def start(self):
        self.robot.hold_current(self.cfg.open)
        est = self.estimate(self.robot.observe())
        self._event("estimate_home", valid=bool(est.valid), confidence=float(est.confidence),
                    T=np.round(est.T_world_obj, 6).tolist())
        self._move("TO_PREGRASP", np.array(self.cfg.observe_joints), self.cfg.open, self.cfg.v_far)
        # The arm lags its target at the end of a move (up to 2.9 deg on the way back after a
        # failed try, A4.md); 0.5 s brings it within 0.013 deg, so both views are the same view.
        self._hold("OBSERVE_SETTLE", self.cfg.open, self.cfg.settle_s)
        self._queue.append(("OBSERVE", None))
        self._next()

    def step(self):
        """One control period. Returns False once DONE or FAILED."""
        if self.state in ("DONE", "FAILED"):
            return False
        q, g = self._seg.at(self.robot.time - self._t0)
        if self.state == "PROBE":
            g = self.probe.grip(self)
        if self.grip_override is not None and self.state in ("TRANSPORT", "PLACE", "PLACE_GUARDED"):
            g = self.grip_override
        if self.grip_controller is not None:
            g_c = self.grip_controller(self, g)
            if g_c is not None:
                g = float(g_c)
        self.robot.command(q, g)
        self.robot.tick()
        if self.state == "PLACE_GUARDED":
            tau = self.robot.external_torque()
            if self.robot.time - self._t0 < 0.2:      # reference while already moving slowly
                self._tau0 = tau
            elif np.abs(tau - self._tau0).max() > self.cfg.contact_torque:
                self._event("contact", tau=np.round(tau - self._tau0, 2).tolist(),
                            z_planned_left=float(self.ik.fk(self._seg.q1)[0][2] - self.ik.fk(q)[0][2]))
                # stop where we are: the release segment starts from the measured joints
                held = self.robot.q()
                self._queue[0] = (self._queue[0][0], Segment(held, held, g, self.cfg.open,
                                                             self.cfg.release_s, 0.0))
                name, ret = self._queue[1]           # RETREAT was planned from below the table
                self._queue[1] = (name, plan_segment(self.ik, held, ret.q1, self.cfg.v_near,
                                                     self.cfg.open, self.cfg.open, self.cfg.t_min))
                self._seg = Segment(held, held, g, g, 0.0, 0.0)
                self._t0 = self.robot.time
        if self.state == "LIFT" and self.lift_trigger is not None and not self._triggered:
            g_new = self.lift_trigger(self)
            if g_new is not None:
                self._triggered = True
                self._event("lift_trigger", grip=float(g_new), finger_m=self.robot.finger())
                self.cfg.closed = float(g_new)
                held = self.robot.q()
                self._seg, self._t0 = Segment(held, held, g, g, 0.0, 0.0), self.robot.time
                self._queue = []
                self._hold("TRIGGER_TIGHTEN", g_new, self.tighten_s or 0.5)
                self._hold("TRIGGER_SETTLE", g_new, self.cfg.settle_s)
                self._move("LIFT", self._sols["lift"], g_new, self.cfg.v_near)
                self._hold("LIFT_SETTLE", g_new, self.cfg.settle_s)
                self._queue.append(("CHECK_LIFT", None))
        if self.state == "PROBE" and self.probe.done:
            self._event("probe", reason=self.probe.reason, mu_hat=self.probe.mu_hat)
            self._seg, self._t0 = Segment(q, q, g, g, 0.0, 0.0), self.robot.time
        for h in self.tick_hooks:
            h(self)
        if self.state not in ("DONE", "FAILED") and self._seg is not None and \
                self.robot.time - self._t0 >= self._seg.duration - 1e-9:
            self._next()
        return self.state not in ("DONE", "FAILED")

    def run(self, max_t: float = 60.0):
        self.start()
        t_end = self.robot.time + max_t
        while self.robot.time < t_end and self.step():
            pass
        if self.state not in ("DONE", "FAILED"):
            self._event("timeout")
            self.state = "FAILED"
        return self.state
