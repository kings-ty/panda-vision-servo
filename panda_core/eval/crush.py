"""ARM-style step 3 (docs/arm/S3.md): a crush limit on the empty can, and grip strategies.

The empty can counts as crushed if the total normal force of the finger pads on it exceeds
F_crush at any tick (evaluation side, MjData). Deformation is not simulated.

Every strategy runs on step 2's grip (`STRONG`: kp 1400, elliptic, multiccd, condim 6). A grip
force F is commanded through the position servo: target = finger - F / kp (B1). The first close,
before any contact, uses the can's known radius for the finger position.

Control sees only SimRobot (joint torques with noise, finger position, pad forces with noise) and
the pose estimate. The rule "a light can is an empty can, and only an empty can is crushable" is
task knowledge given to the robot.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from ..control import plan_segment
from ..estimation import MassProbe, TorqueNoise
from ..estimation.mass import MomentumObserver, mass_matrix, tcp_weight_regressor
from ..sim.robot import CONTROL_DT
from ..estimation.friction import SlipProbe, TactileNoise
from .grip_ctrl import AdmitGrip, SlipStep
from .sort import STRONG, run_episode

G = 9.81
STRATEGIES = ("fixed_max", "fixed_gentle", "weigh", "weigh_tactile", "oracle")
# exploration candidate, not in the approved plan (docs/arm/S3.md): weigh, and on a retry after a
# lost can, close fully (an empty can does not slip at the gentle grip for any task mu)
CANDIDATES = ("weigh_escalate", "weigh_max", "weigh_max_escalate")
# approved for the evaluation (S3.md, "Proposed evaluation setup"): retry at full grip; torque trigger
# tared in the TARE hold (A); 3-axis pad trigger (B) is reported only, not a candidate for "best"
EVAL_EXTRA = ("weigh_max_escalate", "early_max_tare")
EVAL_REPORT_ONLY = ("early_vec",)
SENSING = ("weigh", "weigh_tactile") + EVAL_EXTRA
EVAL_AVOID = True           # every strategy: closing axis away from neighbouring cans (S3.md setting B)
EVAL_CLEARANCE = 0.003      # m: palm clearance above the can top (S3.md setting B)
# exploration round 2 (S3.md): dynamic oracle; heavy-can trigger from joint torque during the lift;
# passive tactile (mu lower bound in the lift, slip monitor in transport)
ROUND2 = ("oracle_dyn", "early_max", "early_shear", "early_fused", "early_tactile")
# round 2b (S3.md): A = torque trigger tared in the empty-hand TARE hold above the can (before any
# palm contact); B = trigger on the upward pad force of a 3-axis pad sensor (robot.tactile3)
ROUND2B = ("early_max_tare", "early_vec")
# step 3b (docs/arm/S3b.md): M1 slip_step, M2 admit (admit_base: with baseline subtraction), M3 early_max_mo
# L1 (docs/track-c/L1.md): attach(robot, ctl, can, task, kp, rec) for strategy "llm", set by
# scripts/l1_astra.py; None otherwise
LLM_ATTACH = None
EXTERNAL_ATTACH: dict = {}   # strategy name -> f(robot, ctl, can, task, kp, rec, close_at)
ROUND3 = ("slip_step", "admit", "admit_base", "admit_up", "early_max_mo")
EVAL3B_REF = ("fixed_max", "fixed_gentle", "weigh_max_escalate", "early_max_tare")   # re-run, unchanged
EVAL3B_NEW = ("slip_step", "admit", "admit_base", "early_max_mo")
SLIP_D_TH = 1.0             # N: M1 slip threshold, change of a pad's tangential magnitude per 20 ms (S3b.md tuning)
SLIP_STEP_N = 5.0           # N: M1 grip force step per detection
MO_K = 30.0                 # 1/s: M3 observer gain
MO_RMS_SKIP_S = 0.1         # s: M3 criterion, RMS over LIFT after its first 0.1 s
ADMIT_K_S = 4.5             # M2 admit_base's k_s (admit keeps the paper's 3.0; S3b.md tuning)
ADMIT_K_I = 3.0             # M2 admit_base's k_i (admit keeps the paper's 3.0)
# exploration only: PVS_S3B="NAME=VALUE,..." overrides the step 3b constants above (recorded in
# the run's config by scripts/arm_s3_eval.py); the evaluation refuses it
S3B_KNOBS = ("SLIP_D_TH", "SLIP_STEP_N", "MO_K", "ADMIT_K_S", "ADMIT_K_I")
for _kv in filter(None, __import__("os").environ.get("PVS_S3B", "").split(",")):
    _k, _v = _kv.split("=")
    assert _k in S3B_KNOBS, _k
    globals()[_k] = float(_v)
TARE_HOLD_S = 0.5           # s: A's empty-hand hold above the can (B1's TARE)
VEC_TRIGGER_N = 2.0         # N: B: rise of the summed upward pad force over its SETTLE tare.
# With palm contact the palm keeps pushing on the held can, so the pads carry weight + palm push:
# the empty can rose by up to 1.47 N on development seeds (run 13, threshold 1.5 then); raised to 2.0
M_TRIGGER_TARE = 0.18       # kg: A's threshold; empty can up to 0.137 kg on development seeds (run 13)
TACTILE3_SIGMA = 0.10       # N per axis per pad, assumed as B1's sensor
SHEAR_FUSED_N = 0.3         # N: the shear condition of the fused trigger (torque AND shear)
# N: rise of the summed pad shear over its tare (end of SETTLE) in the lift above this = heavy. The
# tare matters: closing on the can leaves up to 1.5 N of tangential force per pad on the table (seed
# 9006). The full can at the gentle grip of F_crush 20 adds 3 N of load; the empty can 0.15 N.
SHEAR_TRIGGER_N = 0.6
# kg: lift load above this stops the lift and closes fully. The empty can reads up to 0.089 in the
# first 0.3 s of the lift (a systematic bump, seeds 9000-9002, S3.md); the full can sliding at the
# gentle grip of F_crush 20 at mu 0.2 reads 0.2-0.3
M_TRIGGER = 0.15
TRIGGER_N = 5               # ticks averaged for the load
TARE_S = 0.25               # s: tare = mean tau_ext over the end of the SETTLE hold
MON_LIFT_FRAC = 0.3         # monitor: a pad's normal force below this x command (2 of 3 ticks)
MON_RATIO = 0.8             # monitor: summed shear / normal above this x mu_hat (smoothed)
MU_RATIO_MIN_N = 2.0        # N: the lift's shear/normal ratio is read only above this normal force
# weigh_max*: a can judged not crushable is gripped fully closed, not at SAFETY * W / mu_min
TIGHTEN_S = 0.5             # s: a new transport grip is ramped to in place before moving (S3.md)
F_CRUSH_GRID = (10.0, 20.0, 30.0)
F_CRUSH_CRITERION = 20.0
GENTLE_FRAC = 0.75          # gentle grip = GENTLE_FRAC * F_crush (margin for transients)
SAFETY = 1.5                # as B1
M_CRUSHABLE = 0.10          # kg: an estimated mass below this is taken as the (crushable) empty can
MU_TASK_MIN = 0.2           # lowest finger-can mu of the task; weigh assumes it for a heavy can
F_FLOOR = 5.0               # N: no strategy grips below this
TORQUE_SIGMA = 0.10         # Nm, B1's grasp condition (s0.10)
TACTILE_SIGMA = 0.10        # N, B1 stage 3b evaluation
# B1 stage 3b chosen probe (docs/track-b/B1.md)
PROBE = dict(drop_abs_N=0.2, smooth_n=5, w_min_N=1.0, start_mu=0.15, settle_s=0.2,
             rate_per_W=2.0, regrip_N_s=300.0, lift_frac=0.3)
MASS_CAL = dict(scale=0.9955958638460901, offset=-0.0020017966979539283)   # runs/2026-12-25_b1_mass_estimate_s7000, "hold"
SCORE = {"sorted": 10, "crushed": -10, "wrong_bin": -10, "floor": -5, "not_moved": 0}


@dataclass(frozen=True)
class CrushTask:
    f_crush: float = F_CRUSH_CRITERION

    @property
    def f_gentle(self) -> float:
        return GENTLE_FRAC * self.f_crush


class PadForceMeter:
    """Evaluation: total finger-pad normal force on each can, per tick; its maximum."""

    def __init__(self, scene):
        m = scene.model
        fingers = {m.body("left_finger").id, m.body("right_finger").id}
        self.fing = {g for g in range(m.ngeom) if m.geom_bodyid[g] in fingers}
        self.cans = {g: i for i, g in enumerate(scene.can_geoms)}
        self.f_max = [0.0] * len(scene.can_geoms)
        self.state = None                           # the controller's state, set by a tick hook
        self.f_transport = [[0.0, 0] for _ in scene.can_geoms]   # sum, ticks in TRANSPORT
        self._f = np.zeros(6)

    def __call__(self, m, d):
        tot = [0.0] * len(self.f_max)
        for k, c in enumerate(d.contact[:d.ncon]):
            g1, g2 = c.geom1, c.geom2
            if g1 in self.cans and g2 in self.fing:
                i = self.cans[g1]
            elif g2 in self.cans and g1 in self.fing:
                i = self.cans[g2]
            else:
                continue
            mujoco.mj_contactForce(m, d, k, self._f)
            tot[i] += abs(float(self._f[0]))
        for i, f in enumerate(tot):
            self.f_max[i] = max(self.f_max[i], f)
            if self.state == "TRANSPORT" and f > 0:
                self.f_transport[i][0] += f
                self.f_transport[i][1] += 1


SLIP_MM = (5.0, 30.0)       # diagnostic thresholds: slipping, lost
TILT_DEG = 10.0             # diagnostic: the can turned this far in the hand (about the closing axis)
_HELD = ("LIFT", "LIFT_SETTLE", "PROBE", "REGRIP", "TRIGGER_TIGHTEN", "TRIGGER_SETTLE", "TIGHTEN",
         "TIGHTEN_SETTLE", "TRANSPORT", "PLACE")   # not PLACE_GUARDED: the bin floor pushes the can up


class SlipLog:
    """Evaluation (MjData): how far the can slid down relative to the hand since the start of the
    lift; the first state at each of SLIP_MM, and the largest slide. A controller tick hook."""

    def __init__(self, scene, i, meter):
        self.s, self.i, self.meter = scene, i, meter
        self.hand = scene.model.body("hand").id
        self.ref, self.first, self.max_mm = None, {}, 0.0
        self.tilt_state, self.tilt_max = "", 0.0

    def __call__(self, ctl):
        self.meter.state = ctl.state
        d = self.s.data
        rel = float(d.xpos[self.hand, 2] - d.xpos[self.s.can_bodies[self.i], 2])
        if ctl.state == "CLOSE":
            self.ref = None
        elif ctl.state == "LIFT" and self.ref is None:
            self.ref = rel
        if self.ref is None or ctl.state not in _HELD:
            return
        mm = 1e3 * (rel - self.ref)               # can lower relative to the hand (rel = hand z - can z)
        zc = d.xmat[self.s.can_bodies[self.i]].reshape(3, 3)[:, 2]
        zh = -d.xmat[self.hand].reshape(3, 3)[:, 2]          # hand z points down
        tilt = float(np.degrees(np.arccos(np.clip(zc @ zh, -1, 1))))
        self.tilt_max = max(self.tilt_max, tilt)
        if tilt > TILT_DEG and not self.tilt_state:
            self.tilt_state = f"{ctl.state}@a{ctl.attempt}"
        self.max_mm = max(self.max_mm, mm)
        for th in SLIP_MM:
            if mm > th and th not in self.first:
                self.first[th] = f"{ctl.state}@a{ctl.attempt}"

    def fields(self) -> dict:
        return dict(ev_slip_state=self.first.get(SLIP_MM[0], ""), ev_lost_state=self.first.get(SLIP_MM[1], ""),
                    ev_slip_max_mm=round(self.max_mm, 1), ev_tilt_state=self.tilt_state,
                    ev_tilt_max_deg=round(self.tilt_max, 1))


def target_for(robot_finger: float, force: float, kp: float) -> float:
    return float(np.clip(robot_finger - force / kp, 0.0, 0.04))


def transport_a_max(c) -> float:
    """Peak TCP acceleration of the transport the controller will plan, m/s^2 (its own plan:
    lift pose to above the place point at v_far), by finite differences."""
    q0 = c._sols["lift"]
    r = c.ik.solve(np.r_[c.place_xy, c._grasp_p[2] + c.cfg.lift], c._grasp_R, q0)
    seg = plan_segment(c.ik, q0, r.q, c.cfg.v_far, 0.0, 0.0, c.cfg.t_min)
    dt = 0.005
    p = np.array([c.ik.fk(seg.at(t)[0])[0] for t in np.arange(0.0, seg.duration + dt / 2, dt)])
    a = np.gradient(np.gradient(p, dt, axis=0), dt, axis=0)
    return float(np.linalg.norm(a[2:-2], axis=1).max())


class LiftLoad:
    """Control side. Tick hook: tare tau_ext at the end of SETTLE (can on the table, gripped); in
    LIFT, the load on the hand from the torque change, and the largest pad shear/normal ratio.
    `trigger(ctl)` is a PoseGrasp.lift_trigger: fully closed (0.0) once the load passes M_TRIGGER."""

    def __init__(self, rec: dict, on_trigger=None, mode: str = "torque", tare_state: str = "SETTLE",
                 log_mass: float | None = None):
        # mode: "torque", "shear", "fused", "vec", "mo" (step 3b: momentum observer, tare in TARE);
        # tare_state: where the torque tare is taken. log_mass: the true can mass, used only to log
        # the load-estimate error (S3b.md criterion 3), never by the controller
        self.rec, self.on_trigger, self.mode, self.tare_state = rec, on_trigger, mode, tare_state
        self.log_mass, self.obs = log_mass, None
        self.reset()

    def reset(self):
        self.tare, self.loads, self.ratios, self.mu_lb, self.m_peak, self.sh_peak = [], [], [], None, 0.0, 0.0
        self.qs, self.shears, self.shear_tare = [], [], []
        self.ups, self.up_tare, self.up_peak = [], [], 0.0
        self.loads_mo, self.series, self.t_lift0, self.obs_on = [], [], None, False

    def _obs_step(self, ctl):
        r = ctl.robot
        if self.obs is None:
            self.obs = MomentumObserver(ctl.ik, MO_K, CONTROL_DT)
        if not self.obs_on:
            if not self.tare:
                return
            self.obs.reset(r.q(), np.mean(self.tare, 0))
            self.obs_on = True
            return
        self.obs.update(r.q(), r.external_torque())

    def __call__(self, ctl):
        r = ctl.robot
        if ctl.state == ("TO_ABOVE" if self.tare_state == "TARE" else "CLOSE"):
            if self.tare or self.loads or self.shear_tare:
                self.reset()
            return
        if ctl.state == self.tare_state and r.time - ctl._t0 >= ctl._seg.duration - TARE_S:
            self.tare.append(r.external_torque())
        if self.mode == "mo" and ctl.state in ("DESCEND", "CLOSE", "SETTLE"):
            self._obs_step(ctl)
        if ctl.state == "SETTLE" and r.time - ctl._t0 >= ctl.cfg.settle_s - TARE_S:
            self.shear_tare.append(float(r.tactile()[:, 1].sum()))
            if self.mode == "vec":
                self.up_tare.append(-float(r.tactile3().sum(0)[2]))    # hand z points down
        if ctl.state == "LIFT" and not ctl._triggered and self.mode == "vec":
            self.ups.append(-float(r.tactile3().sum(0)[2]))
        if ctl.state == "LIFT" and not ctl._triggered:
            tac = r.tactile()
            fn, ft = float(tac[:, 0].sum()), float(tac[:, 1].sum())
            self.shears.append(ft)
            if fn > MU_RATIO_MIN_N:
                self.ratios.append(ft / fn)
                sm = float(np.mean(self.ratios[-TRIGGER_N:]))
                self.mu_lb = sm if self.mu_lb is None else max(self.mu_lb, sm)

    def load(self, ctl) -> float | None:
        if not self.tare:
            return None
        q = ctl.robot.q()
        self.qs.append(q)
        if len(self.qs) < 3:
            return None
        # the arm's own torque while it moves (B1 moving_regression): M(q) qdd + D qd, from the
        # measured joint angles by backward differences
        qd = (self.qs[-1] - self.qs[-2]) / CONTROL_DT
        qdd = (self.qs[-1] - 2 * self.qs[-2] + self.qs[-3]) / CONTROL_DT ** 2
        own = mass_matrix(ctl.ik, q) @ qdd + ctl.ik.m.dof_damping[ctl.ik.dof] * qd
        reg = tcp_weight_regressor(ctl.ik, q)
        dtau = ctl.robot.external_torque() - own - np.mean(self.tare, 0)
        self.loads.append(float(reg @ dtau / (reg @ reg)))
        return float(np.mean(self.loads[-TRIGGER_N:])) if len(self.loads) >= TRIGGER_N else None

    def load_mo(self, ctl) -> float | None:
        self._obs_step(ctl)                           # in LIFT the observer steps here, on this tick's q
        if not self.obs_on:
            return None
        reg = tcp_weight_regressor(ctl.ik, ctl.robot.q())
        self.loads_mo.append(float(reg @ self.obs.r / (reg @ reg)))
        return float(np.mean(self.loads_mo[-TRIGGER_N:])) if len(self.loads_mo) >= TRIGGER_N else None

    def rms(self) -> dict:
        """Load-estimate RMS error against the true mass over LIFT (after MO_RMS_SKIP_S), both ways."""
        s = [(fd, mo) for t, fd, mo in self.series if t >= MO_RMS_SKIP_S and fd is not None and mo is not None]
        if not s or self.log_mass is None:
            return dict(rms_fd=None, rms_mo=None, rms_n=len(s))
        a = np.array(s) - self.log_mass
        return dict(rms_fd=float(np.sqrt(np.mean(a[:, 0] ** 2))), rms_mo=float(np.sqrt(np.mean(a[:, 1] ** 2))),
                    rms_n=len(s))

    def trigger(self, ctl):
        m = self.load(ctl)
        if self.mode == "mo":
            if self.t_lift0 is None:
                self.t_lift0 = ctl._t0
            m_fd, m = m, self.load_mo(ctl)
            self.series.append((ctl.robot.time - self.t_lift0, m_fd, m))
        if m is not None:
            self.m_peak = max(self.m_peak, m)
        sh = float(np.mean(self.shears[-TRIGGER_N:]) - np.mean(self.shear_tare)) \
            if len(self.shears) >= TRIGGER_N and self.shear_tare else None
        if sh is not None:
            self.sh_peak = max(self.sh_peak, sh)
        heavy_t = m is not None and m > (M_TRIGGER_TARE if self.tare_state == "TARE" else M_TRIGGER)
        up = float(np.mean(self.ups[-TRIGGER_N:]) - np.mean(self.up_tare)) \
            if len(self.ups) >= TRIGGER_N and self.up_tare else None
        if up is not None:
            self.up_peak = max(self.up_peak, up)
        if self.mode == "vec":
            ok = up is not None and up > VEC_TRIGGER_N
        elif self.mode == "shear":
            ok = sh is not None and sh > SHEAR_TRIGGER_N
        elif self.mode == "fused":
            ok = heavy_t and sh is not None and sh > SHEAR_FUSED_N
        else:
            ok = heavy_t
        if not ok:
            return None
        self.rec.update(trigger_shear_N=sh)
        self.rec.update(triggered=True, trigger_m=m, trigger_t=ctl.robot.time - ctl._t0)
        ctl.cfg.empty_finger = 0.010                  # as fully closed
        if self.on_trigger:
            self.on_trigger(ctl)
        return 0.0


class SlipMonitor:
    """Control side, transport: close fully if a pad's normal force falls below MON_LIFT_FRAC x
    the commanded squeeze in 2 of 3 ticks, or the smoothed shear/normal ratio passes MON_RATIO x mu_hat."""

    def __init__(self, rec: dict):
        self.rec, self.f_cmd, self.mu_hat = rec, None, None
        self._low, self._ratio = [], []

    def __call__(self, ctl):
        if self.f_cmd is None or ctl.grip_override is not None or \
                ctl.state not in ("TRANSPORT", "PLACE", "PLACE_GUARDED"):
            return
        tac = ctl.robot.tactile()
        fn, ft = float(tac[:, 0].sum()), float(tac[:, 1].sum())
        self._low.append(float(tac[:, 0].min()) < MON_LIFT_FRAC * self.f_cmd)
        self._ratio.append(ft / max(fn, 1e-6))
        why = None
        if sum(self._low[-3:]) >= 2:
            why = "pad_low"
        elif len(self._ratio) >= TRIGGER_N and np.mean(self._ratio[-TRIGGER_N:]) > MON_RATIO * self.mu_hat:
            why = "ratio"
        if why:
            ctl.grip_override = 0.0
            self.rec.update(monitor=why, monitor_state=ctl.state)


def install_noise(robot, seed: int):
    """The S3 sensor noise on a SimRobot, seeded per episode (also used by R1's sim_node)."""
    robot.torque_noise = TorqueNoise(TORQUE_SIGMA, 0.0, seed=seed)
    robot.tactile_noise = TactileNoise(TACTILE_SIGMA, seed=seed)
    rng3 = np.random.default_rng([seed, 0x7A3])
    cache = {}

    def t3noise(t):
        if t not in cache:
            cache.clear()
            cache[t] = rng3.normal(0.0, TACTILE3_SIGMA, (2, 3))
        return cache[t]
    robot.tactile3_noise = t3noise


def make_setup(strategy: str, task: CrushTask, scene, seed: int, mu_true: float, log: dict):
    """setup(robot, ctl, i) for run_episode; `log[i]` gets what the strategy saw and chose."""
    kp = STRONG.kp
    f_max_cmd = None            # "fully closed": target 0

    def need(w, mu):
        return SAFETY * w / max(mu, 1e-3)

    def setup(robot, ctl, i):
        can = scene.cans[i]
        if robot.torque_noise is None:
            install_noise(robot, seed)
        rec = log.setdefault(i, {})
        if strategy == "llm":        # L1 (docs/track-c/L1.md): the policy is attached from outside
            LLM_ATTACH(robot, ctl, can, task, kp, rec)
            return
        def close_at(f):        # first close, before contact; the empty check follows the target
            t = target_for(can.radius, f, kp)
            # empty: the finger got past halfway from the can's surface to the target
            ctl.cfg.empty_finger = max(ctl.cfg.empty_finger, t + 0.5 * (can.radius - t))
            return t
        if strategy in EXTERNAL_ATTACH:   # L2 (docs/DATA_CENTRIC_IMITATION_LEARNING.md): learned policies
            ext = EXTERNAL_ATTACH[strategy]
            if getattr(ext, "base", None):    # L2-D: wire a built-in strategy first; the agent replaces parts
                make_setup(ext.base, task, scene, seed, mu_true, log)(robot, ctl, i)
            ext(robot, ctl, can, task, kp, rec, close_at)
            return
        if strategy == "fixed_max":
            rec.update(f_first=f_max_cmd)
            return
        if strategy == "fixed_gentle":
            ctl.cfg.closed = close_at(task.f_gentle)
            rec.update(f_first=task.f_gentle)
            return
        if strategy in ("oracle", "oracle_dyn"):
            crushable = can.mass < M_CRUSHABLE
            def oracle_f(w):
                f = need(w, mu_true)
                return min(max(f, F_FLOOR), task.f_gentle) if crushable else max(f, F_FLOOR)
            f = oracle_f(G * can.mass)
            ctl.cfg.closed = close_at(f)
            rec.update(f_first=f, f_transport=f)
            if strategy == "oracle_dyn":         # in-place tighten to the dynamic need
                def after_lift_oracle(c):
                    a = transport_a_max(c)
                    f2 = oracle_f(can.mass * (G + a))
                    rec.update(a_max=a, f_transport=f2)
                    return target_for(c.robot.finger(), f2, kp)
                ctl.after_lift = after_lift_oracle
                ctl.tighten_s = TIGHTEN_S
            return
        if strategy in ("slip_step", "admit", "admit_base", "admit_up"):
            # step 3b: close gently, then a feedback grip controller from the lift (M1) or from
            # contact (M2) to the end of placing; a retry after a lost can closes fully, as early*
            ctl.cfg.closed = close_at(task.f_gentle)
            rec.update(f_first=task.f_gentle)
            if strategy == "slip_step":
                ctl.grip_controller = SlipStep(rec, task.f_gentle, kp, SLIP_D_TH, SLIP_STEP_N)
            else:
                base = strategy == "admit_base"
                ctl.grip_controller = AdmitGrip(rec, kp, k_i=ADMIT_K_I if base else 3.0,
                                                k_s=ADMIT_K_S if base else 3.0,
                                                baseline=strategy == "admit_base",
                                                ratchet=strategy == "admit_up")
            def escalate3(c):
                if c.attempt > 0 and not rec.get("escalated"):
                    c.cfg.closed, c.cfg.empty_finger = 0.0, 0.010
                    rec["escalated"] = True
            ctl.tick_hooks.append(escalate3)
            return
        # weigh, weigh_tactile: close gently, weigh in the lift hold, then choose
        ctl.cfg.closed = close_at(task.f_gentle)
        mprobe = MassProbe(**MASS_CAL)
        ctl.tick_hooks.append(mprobe)
        probe = None
        lift = None
        if strategy.startswith("early"):
            mode = {"early_max": "torque", "early_max_tare": "torque", "early_shear": "shear",
                    "early_vec": "vec", "early_max_mo": "mo"}.get(strategy, "fused")
            tared = strategy in ("early_max_tare", "early_max_mo")
            lift = LiftLoad(rec, mode=mode, tare_state="TARE" if tared else "SETTLE",
                            log_mass=can.mass if strategy == "early_max_mo" else None)
            if tared:
                ctl.cfg.tare_s = TARE_HOLD_S
            ctl.tick_hooks.append(lift)
            ctl.lift_trigger = lift.trigger
        monitor = None
        if strategy == "early_tactile":
            monitor = SlipMonitor(rec)
            ctl.tick_hooks.append(monitor)
        if strategy in ("weigh_escalate", "weigh_max_escalate") or strategy.startswith("early"):
            def escalate(c):
                if c.attempt > 0 and not rec.get("escalated"):
                    c.cfg.closed, c.cfg.empty_finger = 0.0, 0.010      # as fixed_max
                    rec["escalated"] = True
            ctl.tick_hooks.append(escalate)
        if strategy == "weigh_tactile":
            def weight():
                e = mprobe.estimate()
                return None if e is None else G * e.mean
            probe = SlipProbe(kp=kp, weight_N=weight, f_hold_N=task.f_gentle, **PROBE)
            ctl.probe = probe

        def after_lift(c):
            if rec.get("escalated"):
                rec.update(f_transport=None)
                return 0.0                           # fully closed, as on the retry
            e = mprobe.estimate()
            m_hat = e.mean if e is not None else None
            if lift is not None:
                rec.update(m_lift_peak=lift.m_peak, shear_lift_peak=lift.sh_peak, up_lift_peak=lift.up_peak,
                           mu_lb=lift.mu_lb)
                if lift.mode == "mo" and c.attempt == 0:
                    rec.update(lift.rms())
            crushable = m_hat is not None and m_hat < M_CRUSHABLE and not rec.get("triggered")
            if strategy == "early_tactile" and m_hat is not None and not crushable:
                a = transport_a_max(c)
                mu_hat = lift.mu_lb if lift.mu_lb else MU_TASK_MIN
                f = max(need(m_hat * (G + a), mu_hat), F_FLOOR)
                rec.update(m_hat=m_hat, crushable_hat=False, a_max=a, mu_hat=mu_hat)
                if f >= kp * c.robot.finger():          # at or past fully closed
                    rec.update(f_transport=None)
                    return 0.0
                rec.update(f_transport=f)
                monitor.f_cmd, monitor.mu_hat = f, mu_hat
                return target_for(c.robot.finger(), f, kp)
            if rec.get("triggered") and strategy.startswith("early"):
                rec.update(m_hat=m_hat, crushable_hat=False, f_transport=None)
                return 0.0
            if m_hat is None:                       # no estimate: keep the gentle grip
                f = task.f_gentle
            elif crushable:
                f = min(max(need(G * m_hat, MU_TASK_MIN), F_FLOOR), task.f_gentle)
            elif strategy.startswith("weigh_max") or strategy.startswith("early"):
                rec.update(m_hat=m_hat, crushable_hat=False, f_transport=None)
                return 0.0
            elif strategy in ("weigh", "weigh_escalate"):
                f = max(need(G * m_hat, MU_TASK_MIN), F_FLOOR)
            else:
                mu_hat = probe.mu_hat if probe.mu_hat else 1.0
                f = max(need(G * m_hat, mu_hat), F_FLOOR)
            rec.update(m_hat=m_hat, crushable_hat=crushable, f_transport=f,
                       mu_hat=probe.mu_hat if probe else None, probe_reason=probe.reason if probe else None)
            return target_for(c.robot.finger(), f, kp)

        ctl.after_lift = after_lift
        ctl.tighten_s = TIGHTEN_S
        rec.update(f_first=task.f_gentle)

    return setup


def run_crush_episode(scene, seed: int, strategy: str, task: CrushTask, mu: float,
                      palm_clearance: float | None = None, avoid_neighbours: bool = False,
                      frame_hook=None, max_t_per_can: float = 60.0) -> dict:
    """One sorting episode under a strategy; outcomes with the crush rule applied.
    palm_clearance (round 2, S3.md): palm height above the can top at the grasp, m; None = A4's."""
    log: dict = {}
    meters = {}
    slips = {}

    def setup(robot, ctl, i):
        if "pad" not in meters:
            meters["pad"] = PadForceMeter(scene)
            robot.hooks.append(meters["pad"])
        if palm_clearance is not None:
            ctl.cfg.palm_clearance = palm_clearance
            ctl.grasp_height = ctl.cfg.object_top + palm_clearance - ctl.ik.palm_to_tcp
        inner(robot, ctl, i)
        slips[i] = SlipLog(scene, i, meters["pad"])
        ctl.tick_hooks.append(slips[i])

    inner = make_setup(strategy, task, scene, seed, mu, log)
    r = run_episode(scene, seed, grip=STRONG, setup=setup, avoid_neighbours=avoid_neighbours,
                    frame_hook=frame_hook, max_t_per_can=max_t_per_can)
    for row in r["cans"]:
        i = [c.name for c in scene.cans].index(row["can"])
        f_peak = meters["pad"].f_max[i] if "pad" in meters else 0.0
        crushable = scene.cans[i].mass < M_CRUSHABLE
        row["f_pad_max_N"] = f_peak
        row["crushed"] = bool(crushable and f_peak > task.f_crush)
        row["outcome_s3"] = "crushed" if row["crushed"] else row["outcome"]
        row["score_s3"] = SCORE[row["outcome_s3"]]
        for k, v in log.get(i, {}).items():
            row[k] = v
        if i in slips:
            row.update(slips[i].fields())
        ft = meters["pad"].f_transport[i] if "pad" in meters else [0.0, 0]
        row["ev_f_transport_mean_N"] = ft[0] / ft[1] if ft[1] else None
    return r
