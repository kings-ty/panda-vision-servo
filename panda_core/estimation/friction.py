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
    rate_per_W: float = None     # stage 3b: ramp rate = rate_per_W * weight (1/s), so the slide after
                                 # slip onset, ~ mu * rate * t^3 / (6 m), does not grow as m falls
    start_mu: float = None       # stage 3b: start the ramp at min(f0, weight / start_mu), not at f0
    settle_s: float = 0.0        # stage 3b: hold the start squeeze this long before the shear
                                 # reference, so the step from f0 does not enter it
    lift_frac: float = None      # stage 3b: also slip when one pad's normal force is below
                                 # lift_frac * commanded squeeze in 2 of the last 3 ticks (the pad
                                 # contacts chatter once a light object slides; the mean shear hides it)
    regrip_N_s: float = None     # stage 3b: after the probe, raise the squeeze back to f0 at this
                                 # rate instead of one step (the step threw objects out of the hand)
    f_hold_N: float = None       # ARM step 3: the squeeze commanded before the probe, N; None = the
                                 # target fully closed, f0 = kp * finger (B1)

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
        self._up = None
        self._lift = []                                # (t, force) where the re-grip ramp began

    # --- the probe, called by PoseGrasp in the PROBE state ---------------------------------
    def grip(self, ctl) -> float:
        """Closing target for this tick."""
        r = ctl.robot
        t, finger = r.time, r.finger()
        tac = r.tactile()
        fn, ft = float(tac[:, 0].sum()), float(tac[:, 1].sum())
        if self.t0 is None:
            self.t0 = t
            self.f0 = self.kp * finger if self.f_hold_N is None else self.f_hold_N   # B1: target fully closed
            if self.w_min_N > 0 and self.weight_N is not None:
                w = self.weight_N()
                if w is None or w < self.w_min_N:      # too light to resolve against the noise
                    self.done, self.reason = True, "skipped_light"
                    return self._target(finger, self.f0)
            self._rate, self._fs = self.rate_N_s, self.f0
            w = self.weight_N() if self.weight_N is not None else None
            if w is not None and w > 0:
                if self.rate_per_W:
                    self._rate = self.rate_per_W * w
                if self.start_mu:
                    self._fs = min(self.f0, w / self.start_mu)
        if self._up is not None:                       # re-grip ramp, ends at f0
            f = self._up[1] + self.regrip_N_s * (t - self._up[0])
            if f >= self.f0:
                self.done = True
            return self._target(finger, min(f, self.f0))
        dt = t - self.t0 - self.settle_s
        if dt < 0:
            return self._target(finger, self._fs)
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
                    self.reason = "slip"
                    return self._finish(t, finger, self.f_detect)
            else:
                return self._target(finger, self.f_detect)
        f_cmd = max(self._fs - self._rate * dt, 0.0)
        if dt < self.ref_s:
            self._ref.append(ft)
        else:
            if self.ft_ref is None:
                self.ft_ref = float(np.mean(self._ref))
            self._ft.append(ft)
            sm = float(np.mean(self._ft[-self.smooth_n:]))
            thr = max(self.drop_frac * self.ft_ref, self.drop_abs_N)
            lifted = False
            if self.lift_frac:
                self._lift.append(float(tac[:, 0].min()) < self.lift_frac * f_cmd)
                lifted = sum(self._lift[-3:]) >= 2
            if (len(self._ft) >= self.smooth_n and sm < self.ft_ref - thr) or lifted:
                self.t_detect, self.f_detect = t, f_cmd
                self._win.append((fn, ft))
                return self._target(finger, f_cmd)
        up_s = (self.f0 / self.regrip_N_s) if self.regrip_N_s else 0.0
        if f_cmd <= 0.0 or t - self.t0 >= self.max_s - 0.02 - up_s:
            self.reason = "no_slip"
            return self._finish(t, finger, f_cmd)
        return self._target(finger, f_cmd)

    def _finish(self, t, finger, force):
        if self.regrip_N_s:
            self._up = (t, force)
        else:
            self.done = True
        return self._target(finger, force)

    def _target(self, finger, force):
        return float(np.clip(finger - force / self.kp, 0.0, 0.04))
