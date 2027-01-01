"""L2-F (docs/L2_OBS_PLAN.md): policy inputs beyond the 0.1 s window.

Condition A: the window only (bc.GripMLP, 210 inputs). B: A + the arm controller's current phase,
one-hot over the 18 phases of the train demonstrations plus an "other" slot (229). C: B + the time
since the controller entered that phase, s, scaled by the train mean and std (230).

Both come from our own arm state machine at run time (`ctl.state`, and the time the state changed).
A phase "run" is a maximal stretch of steps with the same (phase, attempt); its elapsed time at step
k is the decision time of step k minus that of the run's first step. In the demonstrations the
recorded t[k] is the time after step k's tick; both differences are the same number of control steps.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import bc
from .demo import OPEN

PHASES = ('CLOSE', 'DESCEND', 'LIFT', 'LIFT_SETTLE', 'OBSERVE_SETTLE', 'PLACE', 'PLACE_GUARDED', 'RELEASE',
          'RETREAT', 'SETTLE', 'TARE', 'TIGHTEN', 'TIGHTEN_SETTLE', 'TO_ABOVE', 'TO_PREGRASP', 'TRANSPORT',
          'TRIGGER_SETTLE', 'TRIGGER_TIGHTEN')
OTHER = len(PHASES)                    # index of the "other" slot
N_PHASE = len(PHASES) + 1
CONDS = ("A", "B", "C")
EXTRA = {"A": 0, "B": N_PHASE, "C": N_PHASE + 1}
_IDX = {p: i for i, p in enumerate(PHASES)}


def phase_id(p) -> int:
    return _IDX.get(str(p), OTHER)


def elapsed(phase, attempt, t) -> np.ndarray:
    """Per step: time since the first step of the current (phase, attempt) run, s."""
    phase, attempt, t = np.asarray(phase), np.asarray(attempt), np.asarray(t, np.float64)
    e = np.zeros(len(t))
    k0 = 0
    for k in range(1, len(t)):
        if phase[k] != phase[k - 1] or attempt[k] != attempt[k - 1]:
            k0 = k
        e[k] = t[k] - t[k0]
    return e


def attach_features(w: bc.Windows, demo_dir) -> bc.Windows:
    """Add w.pid (phase index) and w.elapsed per window, in bc.Windows' order."""
    pid, el = [], []
    for s in w.seeds:
        for c in bc.load_episode(demo_dir / f"{s}.npz"):
            keep = ~np.isnan(c["obs_pre"]).any(1)
            e = elapsed(c["phase"], c["attempt"], c["t"])
            pid.append(np.array([phase_id(p) for p in c["phase"]])[keep])
            el.append(e[keep])
    w.pid, w.elapsed = np.concatenate(pid), np.concatenate(el).astype(np.float32)
    assert len(w.pid) == len(w) and all(phase_id(p) == i for p, i in zip(w.phase, w.pid))
    return w


class ExtNorm:
    """bc.Norm for the window plus the extra inputs of a condition."""

    def __init__(self, base: bc.Norm, cond: str, e_mean: float = 0.0, e_std: float = 1.0):
        self.base, self.cond, self.e_mean, self.e_std = base, cond, float(e_mean), float(e_std)
        self.mean, self.std, self.g_mean, self.g_std = base.mean, base.std, base.g_mean, base.g_std

    @classmethod
    def fit(cls, base: bc.Norm, cond: str, train: bc.Windows):
        return cls(base, cond, float(train.elapsed.mean()), max(float(train.elapsed.std()), 1e-6))

    def extra(self, pid, el) -> np.ndarray:
        pid, el = np.atleast_1d(pid), np.atleast_1d(np.asarray(el, np.float32))
        cols = []
        if self.cond in ("B", "C"):
            oh = np.zeros((len(pid), N_PHASE), np.float32)
            oh[np.arange(len(pid)), pid] = 1.0
            cols.append(oh)
        if self.cond == "C":
            cols.append(((el - self.e_mean) / self.e_std).astype(np.float32)[:, None])
        return np.concatenate(cols, 1) if cols else np.zeros((len(pid), 0), np.float32)

    def x(self, w, idx):
        x = self.base.x(w, idx)
        return np.concatenate([x, self.extra(w.pid[idx], w.elapsed[idx])], 1).astype(np.float32)


def widen(model: bc.GripMLP, n_extra: int) -> bc.GripMLP:
    """A GripMLP with n_extra more inputs: A's weights copied, the new first-layer columns zero.
    Draws no torch random numbers, so the sampler and training see the same RNG state as A."""
    if n_extra == 0:
        return model
    with torch.random.fork_rng():
        m = bc.GripMLP()
        old = model.net[0]
        old_in = old.in_features
        first = nn.Linear(old_in + n_extra, old.out_features)
        with torch.no_grad():
            first.weight.zero_()
            first.weight[:, :old_in] = old.weight
            first.bias.copy_(old.bias)
        m.net[0] = first
        m.net[2].load_state_dict(model.net[2].state_dict())
        m.net[4].load_state_dict(model.net[4].state_dict())
    return m


def trainer(cond: str, train, val, seed: int, norm: ExtNorm, lr: float = 1e-3):
    """L2-E's trainer (frozen normalisation, F0) with the condition's input width."""
    from . import dagger
    t = dagger.trainer(train, val, seed, norm.base)
    if EXTRA[cond]:
        t.model = widen(t.model, EXTRA[cond])
        t.opt = torch.optim.Adam(t.model.parameters(), lr=lr)
    t.norm = norm
    return t


def export(t, norm: ExtNorm) -> dict:
    d = bc.NumpyPolicy.from_torch(t.model, norm.base)[1]
    d.update(cond=norm.cond, e_mean=norm.e_mean, e_std=norm.e_std)
    return d


class ExtPolicy(bc.NumpyPolicy):
    """NumpyPolicy that also takes the controller context {state, elapsed}. `needs_ctx` tells the
    rollout agent to pass it (grip_diag.GripProbeAgent)."""

    def __init__(self, d: dict):
        super().__init__(d)
        self.cond = str(d.get("cond", "A"))
        self.enorm = ExtNorm(self.norm, self.cond, float(d.get("e_mean", 0.0)), float(d.get("e_std", 1.0)))
        self.needs_ctx = self.cond != "A"

    def features(self, window, ctx=None) -> np.ndarray:
        x = ((np.asarray(window, np.float32) - self.norm.mean) / self.norm.std).reshape(-1)
        if self.cond == "A":
            return x
        return np.r_[x, self.enorm.extra(phase_id(ctx["state"]), ctx["elapsed"])[0]].astype(np.float32)

    def __call__(self, window, ctx=None):
        x = self.features(window, ctx)
        for i in range(2):
            x = np.maximum(x @ self.W[i] + self.b[i], 0)
        y = x @ self.W[2] + self.b[2]
        g = float(y[0]) * self.norm.g_std + self.norm.g_mean
        return float(np.clip(g, 0.0, OPEN)), float(1 / (1 + np.exp(-float(y[1]))))

    def forward_batch(self, X, pid, el):
        """Batched: (grip m, p_trigger) for windows X (n, H, FEAT) with phase ids and times in phase."""
        x = ((np.asarray(X, np.float32) - self.norm.mean) / self.norm.std).reshape(len(X), -1)
        if self.cond != "A":
            x = np.concatenate([x, self.enorm.extra(pid, el)], 1)
        for i in range(2):
            x = np.maximum(x @ self.W[i] + self.b[i], 0)
        y = x @ self.W[2] + self.b[2]
        return np.clip(y[:, 0] * self.norm.g_std + self.norm.g_mean, 0.0, OPEN), 1 / (1 + np.exp(-y[:, 1].astype(np.float64)))
