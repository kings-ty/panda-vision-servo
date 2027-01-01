"""L2-G (docs/L2_DART_PLAN.md): noise-injected expert demonstrations (DART-style) for the grip head.

The expert (early_max_tare, its arm script and trigger) runs the episode. The executed grip command
is the expert's planned grip plus a piecewise-constant offset: a new N(0, sigma^2) value every
SEG_S of simulation time, from a generator seeded by the episode seed. The label stays the expert's
planned grip for the state (`g_planned`), so the data hold states where the finger is off together
with the expert's answer. Labelling and truncation are L2-E's (`dagger.collect`).
"""
from __future__ import annotations

import numpy as np

from . import dagger

SEG_S = 0.2
NOISE_STREAM = 7                  # SeedSequence key, so the noise stream is not any other stream of the episode
SIGMAS_M = (0.003, 0.002, 0.001)  # tried in this order (plan: first with >= 80% of cans not truncated)
MIN_UNCUT = 0.80


class Noise:
    """offset(t) = table[floor(t / SEG_S)], a fixed table per (seed, sigma). Callable as grip_diag's delta."""

    def __init__(self, seed: int, sigma: float, n_seg: int = 4000):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), NOISE_STREAM]))
        self.sigma = float(sigma)
        self.table = rng.standard_normal(n_seg) * self.sigma
        self.log: list[tuple[float, float]] = []

    def offset(self, t: float) -> float:
        return float(self.table[min(int(np.floor(t / SEG_S + 1e-9)), len(self.table) - 1)])

    def __call__(self, ctl, k) -> float:
        d = self.offset(ctl.robot.time)
        self.log.append((ctl.robot.time, d))
        return d


def collect(seed: int, sigma: float):
    """One DART episode. Returns (rows, episode dict for bc.save_episode, info, noise)."""
    noise = Noise(seed, sigma)
    rows, ep, info = dagger.collect(seed, None, handover=None, delta=noise)
    for x in info:
        x["sigma_m"] = sigma
    return rows, ep, info, noise
