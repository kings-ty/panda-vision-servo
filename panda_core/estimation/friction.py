"""B1 stage 3: friction from a shear drop while the object hangs (docs/track-b/B1.md).

The probe lowers the commanded squeeze at a fixed rate. While the grip carries the weight, the
summed shear F_t on the pads equals the weight; once it cannot, the object slides and F_t falls to
mu * F_n. Slip is taken where the smoothed F_t first drops below the reference by more than a
threshold; mu_hat is mean(F_t) / mean(F_n) over a short window after that, with the command held.
Control side only: it reads robot.tactile() and robot.finger(), never MjData.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TactileNoise:
    """Pad sensor model: i.i.d. Gaussian per pad, per channel (normal, shear), per control tick.
    Assumed values, not a measured sensor."""
    sigma: float = 0.0           # N
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _cache: tuple = field(init=False, repr=False, default=(None, None))

    def __post_init__(self):
        self._rng = np.random.default_rng([self.seed, 0x7AC])

    def __call__(self, t: float) -> np.ndarray:
        if self._cache[0] != t:
            n = self._rng.normal(0.0, self.sigma, (2, 2)) if self.sigma else np.zeros((2, 2))
            self._cache = (t, n)
        return self._cache[1]


@dataclass
class SlipProbe:
    kp: float                    # gripper servo gain, N/m: squeeze ~ kp * (finger - target)
    rate_N_s: float = 10.0       # how fast the commanded squeeze is lowered
    ref_s: float = 0.1           # shear reference: mean over the first ref_s of the probe
    smooth_n: int = 5            # moving average of the summed shear, ticks
    drop_frac: float = 0.03      # slip when smoothed shear < ref - max(drop_frac*ref, drop_abs_N)
    drop_abs_N: float = 0.0
    window_s: float = 0.05       # mu_hat window after detection, command held
    max_s: float = 4.0           # probe segment length (ends earlier on detection)
    mu_min: float = 0.0          # a detection whose window gives mu_hat < mu_min is rejected and
                                 # the ramp goes on (round 2 of tuning, B1.md); 0 = off
    w_min_N: float = 0.0         # skip the probe when the estimated weight is below this (round 3)
    weight_N: object = None      # callable () -> estimated weight in N (from the torque estimate)

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.t0 = None
        self.f0 = None
        self.ft_ref = None
        self._ref, self._ft, self._win = [], [], []
        self.t_detect = None
        self.f_detect = None
        self.mu_hat = None
        self.done = False
        self.reason = None
        self.rejected = 0

    # --- the probe, called by PoseGrasp in the PROBE state ---------------------------------
    def grip(self, ctl) -> float:
        """Closing target for this tick."""
        r = ctl.robot
        t, finger = r.time, r.finger()
        tac = r.tactile()
        fn, ft = float(tac[:, 0].sum()), float(tac[:, 1].sum())
        if self.t0 is None:
            self.t0 = t
            self.f0 = self.kp * finger                 # squeeze with the target fully closed
            if self.w_min_N > 0 and self.weight_N is not None:
                w = self.weight_N()
                if w is None or w < self.w_min_N:      # too light to resolve against the noise
                    self.done, self.reason = True, "skipped_light"
                    return self._target(finger, self.f0)
        dt = t - self.t0
        if self.t_detect is not None:                  # window after detection, command held
            self._win.append((fn, ft))
            if t - self.t_detect >= self.window_s - 1e-9:
                a = np.array(self._win)
                mu_hat = float(max(a[:, 1].mean(), 0.0) / max(a[:, 0].mean(), 1e-6))
                if mu_hat < self.mu_min:               # implausible: squeeze far above the need
                    self.rejected += 1
                    self.t_detect, self.f_detect, self._win = None, None, []
                    self._ft = []
                else:
                    self.mu_hat = mu_hat
                    self.done, self.reason = True, "slip"
                    return self._target(finger, self.f_detect)
            else:
                return self._target(finger, self.f_detect)
        f_cmd = max(self.f0 - self.rate_N_s * dt, 0.0)
        if dt < self.ref_s:
            self._ref.append(ft)
        else:
            if self.ft_ref is None:
                self.ft_ref = float(np.mean(self._ref))
            self._ft.append(ft)
            sm = float(np.mean(self._ft[-self.smooth_n:]))
            thr = max(self.drop_frac * self.ft_ref, self.drop_abs_N)
            if len(self._ft) >= self.smooth_n and sm < self.ft_ref - thr:
                self.t_detect, self.f_detect = t, f_cmd
                self._win.append((fn, ft))
                return self._target(finger, f_cmd)
        if f_cmd <= 0.0 or dt >= self.max_s - 0.02:
            self.done, self.reason = True, "no_slip"
        return self._target(finger, f_cmd)

    def _target(self, finger, force):
        return float(np.clip(finger - force / self.kp, 0.0, 0.04))
