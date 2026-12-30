"""B1 stage 1: object mass from the arm's external joint torques (docs/track-b/B1.md).

While the lifted object hangs still (LIFT_SETTLE), the joint torques that hold it are those of a
point weight at the grasp point: tau_ext ≈ m · J_p(q)ᵀ (0, 0, g). The mass is the least-squares
fit over the 7 joints and all samples of the hold. Only proprioception is used: J_p comes from
the joint angles through the controller's own kinematics model, not from MjData.

The object's centre of mass is not at the grasp point (B1.md), so a hanging object adds a small
moment; that error is measured, not modelled. A linear calibration m = scale · m_fit + offset can
be fitted on tuning seeds.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

G = 9.81


@dataclass(frozen=True)
class PhysEstimate:
    """One physical parameter estimate (docs/PLAN.md interfaces)."""
    name: str
    mean: float
    std: float            # standard error of the mean from the samples' scatter
    n_samples: int


@dataclass
class TorqueNoise:
    """tau_ext sensor model: i.i.d. Gaussian per joint per control tick, plus one constant bias
    per joint drawn once per run. Assumed values, not a measured real sensor (B1.md)."""
    sigma: float = 0.0           # Nm, per sample
    bias_sigma: float = 0.0      # Nm, per run
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _bias: np.ndarray = field(init=False, repr=False)
    _cache: tuple = field(init=False, repr=False, default=(None, None))

    def __post_init__(self):
        self._rng = np.random.default_rng([self.seed, 0x7A0])
        self._bias = self._rng.normal(0.0, self.bias_sigma, 7) if self.bias_sigma else np.zeros(7)

    def __call__(self, t: float) -> np.ndarray:
        """Noise for the reading at sim time t; the same value if read twice in one tick."""
        if self._cache[0] != t:
            n = self._rng.normal(0.0, self.sigma, 7) if self.sigma else np.zeros(7)
            self._cache = (t, self._bias + n)
        return self._cache[1]


def tcp_weight_regressor(ik, q) -> np.ndarray:
    """J_p(q)ᵀ (0, 0, g) at the TCP: joint torques per kg hung at the grasp point, (7,)."""
    m, d = ik.m, ik.d
    ik.fk(q)
    mujoco.mj_comPos(m, d)
    hand = ik.hand
    p = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ ik.tcp_in_hand
    jac = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jac, None, p, hand)
    return jac[:, ik.dof].T @ np.array([0.0, 0.0, G])


def fit_mass(taus, regs) -> tuple[float, float]:
    """Least squares over samples: (mass, standard error). taus and regs are (n, 7)."""
    taus, regs = np.asarray(taus, float), np.asarray(regs, float)
    m = float(np.sum(regs * taus) / np.sum(regs * regs))
    per = np.sum(regs * taus, 1) / np.sum(regs * regs, 1)
    se = float(np.std(per, ddof=1) / np.sqrt(len(per))) if len(per) > 1 else float("nan")
    return m, se


def mass_matrix(ik, q) -> np.ndarray:
    """Arm joint-space inertia M(q), armature included, from the kinematics model (7, 7).
    Fixed 2026-12-30 (ARM step 3b, docs/arm/S3b.md): in MuJoCo 3.3 mj_crb no longer fills qM
    (mj_makeM does), so this returned zeros and every M(q) qdd term before was 0."""
    m, d = ik.m, ik.d
    ik.fk(q)
    mujoco.mj_comPos(m, d)
    mujoco.mj_makeM(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, M, d.qM)
    return M[np.ix_(ik.dof, ik.dof)]


def moving_regression(ik, qs, taus, dt: float, damping_scale: float = 1.0):
    """For samples taken while the arm moves (B1.md, stage 1, harder probes): remove the arm's own
    inertia M(q) q̈ and the joint damping D q̇ from tau_ext, and use the TCP's acceleration in the
    regressor, J_pᵀ (g + a). Velocities and accelerations are finite differences of the joint
    angles. damping_scale != 1 models a damping coefficient known with that error.
    Returns (taus_compensated, regressors), both (n, 7)."""
    qs, taus = np.asarray(qs, float), np.asarray(taus, float)
    qd = np.gradient(qs, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    p = np.array([ik.fk(q)[0] for q in qs])
    acc = np.gradient(np.gradient(p, dt, axis=0), dt, axis=0)
    D = ik.m.dof_damping[ik.dof] * damping_scale
    comp, regs = [], []
    for q, v, a, ad in zip(qs, qd, qdd, acc):
        comp.append(mass_matrix(ik, q) @ a + D * v)
        ik.fk(q)
        mujoco.mj_comPos(ik.m, ik.d)
        pt = ik.d.xpos[ik.hand] + ik.d.xmat[ik.hand].reshape(3, 3) @ ik.tcp_in_hand
        jac = np.zeros((3, ik.m.nv))
        mujoco.mj_jac(ik.m, ik.d, jac, None, pt, ik.hand)
        regs.append(jac[:, ik.dof].T @ (np.array([0.0, 0.0, G]) + ad))
    return taus - np.array(comp), np.array(regs)


class MassProbe:
    """A PoseGrasp tick hook: collects tau_ext and the regressor during the lift hold. With
    record_all it also logs (t, q, tau_ext) in TARE, LIFT and LIFT_SETTLE for offline estimators."""

    def __init__(self, state: str = "LIFT_SETTLE", skip_s: float = 0.25,
                 scale: float = 1.0, offset: float = 0.0, record_all: bool = False):
        self.state, self.skip_s = state, skip_s
        self.scale, self.offset = scale, offset
        self.taus: list[np.ndarray] = []
        self.regs: list[np.ndarray] = []
        self.attempt = None
        self.record_all = record_all
        self.log: dict[str, list] = {}

    def __call__(self, ctl) -> None:
        if self.attempt != ctl.attempt and ctl.state in ("TARE", "LIFT", self.state):
            self.taus, self.regs, self.log, self.attempt = [], [], {}, ctl.attempt   # a retry restarts
        if self.record_all and ctl.state in ("TARE", "LIFT", "LIFT_SETTLE"):
            self.log.setdefault(ctl.state, []).append(
                (ctl.robot.time - ctl._t0, ctl.robot.q(), ctl.robot.external_torque()))
        if ctl.state != self.state or ctl.robot.time - ctl._t0 <= self.skip_s:
            return
        q = ctl.robot.q()
        self.taus.append(ctl.robot.external_torque())
        self.regs.append(tcp_weight_regressor(ctl.ik, q))

    def raw(self) -> tuple[float, float]:
        return fit_mass(self.taus, self.regs)

    def estimate(self) -> PhysEstimate | None:
        if len(self.taus) < 2:
            return None
        m, se = self.raw()
        return PhysEstimate("mass", self.scale * m + self.offset, abs(self.scale) * se, len(self.taus))


class MomentumObserver:
    """Generalized-momentum residual (De Luca et al.; Haddadin, De Luca, Albu-Schaeffer, IEEE T-RO
    2017), on top of tau_ext = tau - g - C qd (SimRobot.external_torque, as the Panda reports it):
        r = K_O [ integral(tau_ext - tare - D qd + Mdot qd - r) dt - (M qd - p0) ]
    so that dr/dt = K_O (w - r), with w = tau_ext - tare - M qdd - D qd the joint torque of the
    payload. No joint acceleration is formed and M is not inverted; qd is the backward difference
    of the measured joints, Mdot that of M(q) (ARM step 3b, docs/arm/S3b.md)."""

    def __init__(self, ik, k_o: float, dt: float):
        self.ik, self.k_o, self.dt = ik, k_o, dt
        self.D = ik.m.dof_damping[ik.dof]
        self.q_prev = None

    def reset(self, q, tare=None):
        self.q_prev, self.M_prev = np.asarray(q, float).copy(), mass_matrix(self.ik, q)
        self.tare = np.zeros(7) if tare is None else np.asarray(tare, float)
        self.p0, self.integral, self.r = None, np.zeros(7), np.zeros(7)

    def update(self, q, tau_ext) -> np.ndarray:
        q = np.asarray(q, float)
        qd = (q - self.q_prev) / self.dt
        M = mass_matrix(self.ik, q)
        p = M @ qd
        if self.p0 is None:
            self.p0 = p
        Md = (M - self.M_prev) / self.dt
        self.integral += (np.asarray(tau_ext, float) - self.tare - self.D * qd + Md @ qd - self.r) * self.dt
        self.r = self.k_o * (self.integral - (p - self.p0))
        self.q_prev, self.M_prev = q, M
        return self.r
