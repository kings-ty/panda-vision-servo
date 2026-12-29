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

from ..estimation import MassProbe, TorqueNoise
from ..estimation.friction import SlipProbe, TactileNoise
from .sort import STRONG, run_episode

G = 9.81
STRATEGIES = ("fixed_max", "fixed_gentle", "weigh", "weigh_tactile", "oracle")
# exploration candidate, not in the approved plan (docs/arm/S3.md): weigh, and on a retry after a
# lost can, close fully (an empty can does not slip at the gentle grip for any task mu)
CANDIDATES = ("weigh_escalate", "weigh_max", "weigh_max_escalate")
EVAL_EXTRA = ("weigh_max_escalate",)       # proposed for the evaluation (S3.md), pending approval
SENSING = ("weigh", "weigh_tactile") + EVAL_EXTRA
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


def target_for(robot_finger: float, force: float, kp: float) -> float:
    return float(np.clip(robot_finger - force / kp, 0.0, 0.04))


def make_setup(strategy: str, task: CrushTask, scene, seed: int, mu_true: float, log: dict):
    """setup(robot, ctl, i) for run_episode; `log[i]` gets what the strategy saw and chose."""
    kp = STRONG.kp
    f_max_cmd = None            # "fully closed": target 0

    def need(w, mu):
        return SAFETY * w / max(mu, 1e-3)

    def setup(robot, ctl, i):
        can = scene.cans[i]
        if robot.torque_noise is None:
            robot.torque_noise = TorqueNoise(TORQUE_SIGMA, 0.0, seed=seed)
            robot.tactile_noise = TactileNoise(TACTILE_SIGMA, seed=seed)
        rec = log.setdefault(i, {})
        def close_at(f):        # first close, before contact; the empty check follows the target
            t = target_for(can.radius, f, kp)
            # empty: the finger got past halfway from the can's surface to the target
            ctl.cfg.empty_finger = max(ctl.cfg.empty_finger, t + 0.5 * (can.radius - t))
            return t
        if strategy == "fixed_max":
            rec.update(f_first=f_max_cmd)
            return
        if strategy == "fixed_gentle":
            ctl.cfg.closed = close_at(task.f_gentle)
            rec.update(f_first=task.f_gentle)
            return
        if strategy == "oracle":
            crushable = can.mass < M_CRUSHABLE
            f = need(G * can.mass, mu_true)
            f = min(max(f, F_FLOOR), task.f_gentle) if crushable else max(f, F_FLOOR)
            ctl.cfg.closed = close_at(f)
            rec.update(f_first=f, f_transport=f)
            return
        # weigh, weigh_tactile: close gently, weigh in the lift hold, then choose
        ctl.cfg.closed = close_at(task.f_gentle)
        mprobe = MassProbe(**MASS_CAL)
        ctl.tick_hooks.append(mprobe)
        probe = None
        if strategy in ("weigh_escalate", "weigh_max_escalate"):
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
            crushable = m_hat is not None and m_hat < M_CRUSHABLE
            if m_hat is None:                       # no estimate: keep the gentle grip
                f = task.f_gentle
            elif crushable:
                f = min(max(need(G * m_hat, MU_TASK_MIN), F_FLOOR), task.f_gentle)
            elif strategy.startswith("weigh_max"):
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


def run_crush_episode(scene, seed: int, strategy: str, task: CrushTask, mu: float) -> dict:
    """One sorting episode under a strategy; outcomes with the crush rule applied."""
    log: dict = {}
    meters = {}

    def setup(robot, ctl, i):
        if "pad" not in meters:
            meters["pad"] = PadForceMeter(scene)
            robot.hooks.append(meters["pad"])
        inner(robot, ctl, i)

    inner = make_setup(strategy, task, scene, seed, mu, log)
    r = run_episode(scene, seed, grip=STRONG, setup=setup)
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
    return r
