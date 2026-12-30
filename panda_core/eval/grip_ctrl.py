"""ARM step 3b (docs/arm/S3b.md): feedback grip controllers from the literature, on the simulated
3-axis pad sensor (SimRobot.tactile3: per pad, hand frame; y = the closing axis, x and z tangential).

Both are PoseGrasp.grip_controller callables: (ctl, g_planned) -> finger target or None (keep the
plan). The grip is commanded as a force through the finger servo, target = finger - F / kp.
"""
from __future__ import annotations

import numpy as np

# states in which the controllers command the grip (from the lift to the end of placing)
HOLD_STATES = ("LIFT", "LIFT_SETTLE", "TRIGGER_TIGHTEN", "TRIGGER_SETTLE", "TIGHTEN", "TIGHTEN_SETTLE",
               "TRANSPORT", "PLACE", "PLACE_GUARDED")
# M1 detects slip only until placing: setting the can down changes the tangential force as slip
# does (development seeds: 48 of 72 first false steps on empty cans were in PLACE / PLACE_GUARDED)
DETECT_STATES = HOLD_STATES[:-2]


def _target(finger: float, force: float, kp: float) -> float:
    return float(np.clip(finger - force / kp, 0.0, 0.04))


def pad_forces(tac3: np.ndarray, base: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """(summed normal force, per-pad tangential magnitude) from tactile3 (2, 3); base (2, 2) is
    subtracted from the tangential (x, z) components first."""
    fn = float(np.abs(tac3[:, 1]).sum())
    t = tac3[:, [0, 2]]
    if base is not None:
        t = t - base
    return fn, np.linalg.norm(t, axis=1)


class SlipStep:
    """M1, after Wong & Zhu (Front. Robot. AI 13:1735467, 2026): baseline = mean of the first
    `n_base` readings after contact; slip = the baseline-subtracted tangential magnitude of a pad
    changes by more than `d_th` between consecutive readings (at `every` control ticks, 50 Hz);
    on slip the grip force command rises by `step`, up to fully closed. Starts at f_start."""

    def __init__(self, rec: dict, f_start: float, kp: float, d_th: float, step: float,
                 n_base: int = 20, every: int = 2):
        self.rec, self.f_start, self.kp, self.d_th, self.step = rec, f_start, kp, d_th, step
        self.n_base, self.every = n_base, every
        self.reset()

    def reset(self):
        self.f_cmd, self.base_s, self.base, self.prev, self.k, self.steps = self.f_start, [], None, None, 0, 0

    def __call__(self, ctl, g):
        if self.rec.get("escalated"):
            return None
        st = ctl.state
        if st == "CLOSE":
            if self.base_s or self.steps or self.prev is not None:
                self.reset()
            return None
        self.k += 1
        if self.k % self.every:
            return self._out(ctl, st)
        tac = ctl.robot.tactile3()
        if st == "SETTLE":
            if len(self.base_s) < self.n_base:
                self.base_s.append(tac[:, [0, 2]].copy())
            return None
        if st not in HOLD_STATES:
            return None
        if self.base is None:
            self.base = np.mean(self.base_s, 0) if self.base_s else np.zeros((2, 2))
        _, ft = pad_forces(tac, self.base)
        if st in DETECT_STATES and self.prev is not None and float(np.abs(ft - self.prev).max()) > self.d_th:
            self.f_cmd = min(self.f_cmd + self.step, self.kp * 0.04)     # at most the fully-open squeeze
            self.steps += 1
            self.rec.update(slip_steps=self.steps, f_cmd_max=self.f_cmd)
            self.rec.setdefault("slip_first_state", st)
        self.prev = ft
        return self._out(ctl, st)

    def _out(self, ctl, st):
        if st not in HOLD_STATES:
            return None
        f_full = self.kp * ctl.robot.finger()
        return 0.0 if self.f_cmd >= f_full else _target(ctl.robot.finger(), self.f_cmd, self.kp)


class AdmitGrip:
    """M2, after Pavlic et al. (arXiv 2609.12737, IROS 2026), Eq. 10-13, on the summed pad forces:
        f_n0 <- max(f_min, f_n0 + k_i * (|f_t|(k) - |f_t|(k-1)))      (Eq. 10-11)
        f_nd  = min(f_max, f_n0 + k_s * |f_t|)                         (Eq. 12)
        M u'' + D u' + K u = f_nd - f_n                                 (Eq. 13)
    u is added to the grip force command (N), so K_e = 1 in these units; the paper's M, D, K are in
    gripper counts and are rescaled (S3b.md). Active from SETTLE (after contact) to the end of
    placing. With `baseline`, the tangential force at the start of SETTLE is subtracted (as M1);
    with `ratchet`, Eq. 11 only increases f_n0."""

    def __init__(self, rec: dict, kp: float, k_i: float = 3.0, k_s: float = 3.0, f_min: float = 0.6,
                 f_max: float | None = None, M: float = 0.002, D: float = 0.1, K: float = 0.05,
                 dt: float = 0.01, baseline: bool = False, n_base: int = 10, ratchet: bool = False):
        self.rec, self.kp, self.k_i, self.k_s, self.f_min, self.f_max = rec, kp, k_i, k_s, f_min, f_max
        self.M, self.D, self.K, self.dt, self.baseline, self.n_base = M, D, K, dt, baseline, n_base
        self.ratchet = ratchet          # Eq. 11 only raises f_n0 (the paper's text describes only an increase)
        self.reset()

    def reset(self):
        self.f_ref, self.u, self.v, self.f_n0, self.ft_prev = None, 0.0, 0.0, self.f_min, None
        self.base_s, self.base, self.f_c_max, self.f_c_sum, self.n = [], None, 0.0, 0.0, 0

    def __call__(self, ctl, g):
        if self.rec.get("escalated"):
            return None
        st = ctl.state
        if st == "CLOSE":
            if self.f_ref is not None:
                self.reset()
            return None
        if st != "SETTLE" and st not in HOLD_STATES:
            return None
        tac = ctl.robot.tactile3()
        if self.baseline and self.base is None:
            if len(self.base_s) < self.n_base:
                self.base_s.append(tac[:, [0, 2]].copy())
                return None                 # hold the closing grip while the baseline is taken
            self.base = np.mean(self.base_s, 0)
        fn, ft_pad = pad_forces(tac, self.base)
        ft = float(ft_pad.sum())
        if self.f_ref is None:
            self.f_ref = fn                 # the force the closing grip reached
        f_full = self.kp * ctl.robot.finger()
        f_max = f_full if self.f_max is None else self.f_max
        if self.ft_prev is not None:
            dft = ft - self.ft_prev
            self.f_n0 = max(self.f_min, self.f_n0 + self.k_i * (max(dft, 0.0) if self.ratchet else dft))
        self.ft_prev = ft
        f_nd = min(f_max, self.f_n0 + self.k_s * ft)
        e = f_nd - fn
        # semi-implicit step of Eq. 13 (damping implicit: stable for any D dt / M)
        self.v = (self.v + self.dt * (e - self.K * self.u) / self.M) / (1.0 + self.dt * self.D / self.M)
        self.u += self.dt * self.v
        f_c = float(np.clip(self.f_ref + self.u, 0.0, f_full))
        self.f_c_max = max(self.f_c_max, f_c)
        if st == "TRANSPORT":
            self.f_c_sum += f_c
            self.n += 1
        self.rec.update(admit_f_c_max=self.f_c_max, admit_f_transport=self.f_c_sum / self.n if self.n else None)
        return 0.0 if f_c >= f_full else _target(ctl.robot.finger(), f_c, self.kp)
