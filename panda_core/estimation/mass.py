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


class MassProbe:
    """A PoseGrasp tick hook: collects tau_ext and the regressor during the lift hold."""

    def __init__(self, state: str = "LIFT_SETTLE", skip_s: float = 0.25,
                 scale: float = 1.0, offset: float = 0.0):
        self.state, self.skip_s = state, skip_s
        self.scale, self.offset = scale, offset
        self.taus: list[np.ndarray] = []
        self.regs: list[np.ndarray] = []
        self.attempt = None

    def __call__(self, ctl) -> None:
        if ctl.state != self.state or ctl.robot.time - ctl._t0 <= self.skip_s:
            return
        if self.attempt != ctl.attempt:          # a retry starts a new hold
            self.taus, self.regs, self.attempt = [], [], ctl.attempt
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
