"""L2-E (docs/L2_DAGGER_PLAN.md): DAgger for the grip head.

Collection: the BC policy controls the grip (beta = 0), the expert controls the trigger and the arm.
Every tick is labelled with the expert's answer for the state the rollout is in: the grip label is
`g_planned` (the expert planner's grip for this controller state, as in L2-D2), and the trigger label
is the expert trigger's own decision ("the expert has stopped to tighten before step k in this
attempt", as `demo._arrays`). Episodes are written in the demonstration format (`bc.save_episode`),
so `bc.Windows` loads them unchanged.

Truncation: a can stops being labelled at its first irreversible failure. For the empty can (the only
crushable one, crush.py) this is pad force above F_crush. For either can it is a retry (attempt > 0),
and for a can that ends on the floor the last tick with pad contact. The rows after the cut get NaN
observations, which `bc.Windows` treats as invalid (no window).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..eval import crush
from . import bc, grip_diag as gd
from .demo import CONTROL_DT, FEAT

M_CRUSHABLE = crush.M_CRUSHABLE
F_CRUSH = crush.F_CRUSH_CRITERION


def collect(seed: int, pol, handover="start", delta=0.0):
    """One DAgger rollout: BC grip, expert trigger. Returns (rows, episode dict for bc.save_episode, info).
    L2-G (DART) passes pol=None, handover=None and a noise schedule as delta: the expert's grip plus noise,
    labelled and truncated the same way."""
    trig = {}

    def post(scene, ctl, i, agent):
        trig.setdefault(i, []).append(bool(ctl._triggered))

    rows, cans = gd.run(seed, pol, handover=handover, trig="expert", delta=delta, post_hook=post)
    out, info = [], []
    outcome = {r["can"]: r["outcome_s3"] for r in rows}
    for i, c in enumerate(cans):
        n = len(c["phase"])
        t = np.asarray(trig[i], bool)
        att = np.asarray(c["attempt"])
        lab = np.r_[False, t[:-1] & (att[:-1] == att[1:])]
        cut, why = cut_index(c, outcome.get(c["name"]))
        obs = c["obs"].astype(np.float64).copy()
        plan = c["plan"].astype(np.float64)
        # a tick without an expert query (the episode's first command) has no label: no window
        obs[np.isnan(plan)] = np.nan
        obs[cut:] = np.nan
        out.append(dict(obs_pre=obs, grip=np.nan_to_num(plan, nan=0.0), trig=lab, phase=np.asarray(c["phase"]),
                        attempt=att, t=np.arange(n) * CONTROL_DT))
        info.append(dict(seed=seed, can=c["name"], n=n, cut=cut, cut_reason=why, labelled=int((~np.isnan(obs[:, 0])).sum()),
                         outcome=outcome.get(c["name"])))
    return rows, dict(cans=out), info


def cut_index(c: dict, outcome: str | None):
    """(first unlabelled tick, reason) for one can of a collection rollout."""
    n = len(c["phase"])
    cands = []
    if c["mass"] < M_CRUSHABLE:
        k = np.flatnonzero(c["pad"] > F_CRUSH)
        if len(k):
            cands.append((int(k[0]), "crush"))
    k = np.flatnonzero(np.asarray(c["attempt"]) > 0)
    if len(k):
        cands.append((int(k[0]), "retry"))
    if outcome == "floor":
        k = np.flatnonzero(c["pad"] > 0)
        cands.append((int(k[-1]) + 1 if len(k) else 0, "floor"))
    return min(cands) if cands else (n, "none")


# --- data sets ----------------------------------------------------------------------------------
class Pooled:
    """bc.Windows-compatible union of several (episode dir, seeds) sets, optionally a subset of the
    windows of one part. Only the attributes the trainer and sampler read are provided."""

    def __init__(self, parts):
        obs, grip, trig, phase, hist, ep, ids = [], [], [], [], [], [], []
        base = 0
        for w, keep in parts:
            j = np.arange(len(w)) if keep is None else np.asarray(keep)
            obs.append(w.obs)
            grip.append(w.grip[j]); trig.append(w.trig[j]); phase.append(w.phase[j])
            hist.append(w.hist[j] + base); ep.append(w.episode[j])
            ids += [w.ids[x] for x in j]
            base += len(w.obs)
        self.obs = np.concatenate(obs)
        self.grip = np.concatenate(grip)
        self.trig = np.concatenate(trig)
        self.phase = np.concatenate(phase)
        self.hist = np.concatenate(hist)
        self.episode = np.concatenate(ep)
        self.ids = ids
        assert len(set(ids)) == len(ids), "window ids must be unique"

    def __len__(self):
        return len(self.ids)

    def ids_sha256(self):
        return hashlib.sha256("\n".join(sorted(self.ids)).encode()).hexdigest()


def trainer(train, val, seed, norm: bc.Norm, strategy="F0"):
    """bc.Trainer with a frozen normalisation (fitted once on the base train windows)."""
    t = bc.Trainer(strategy, train, val, seed)
    t.norm = norm
    import torch
    t.Xg = torch.as_tensor((train.grip - norm.g_mean) / norm.g_std)
    return t


def init_hash(seed: int) -> str:
    """Hash of the initial weights for a training seed (same for both arms)."""
    import torch
    torch.manual_seed(seed)
    m = bc.GripMLP()
    h = hashlib.sha256()
    for v in m.state_dict().values():
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def demo_subset(w_demo, n: int, seed: int):
    """The first n windows of a fixed random permutation of the expert-demo pool (nested across rounds)."""
    if n > len(w_demo):
        raise ValueError(f"demo pool has {len(w_demo)} windows, {n} needed")
    return np.sort(np.random.default_rng(1000 + seed).permutation(len(w_demo))[:n])


def window_count(ep: dict) -> int:
    return int(sum((~np.isnan(c["obs_pre"][:, 0])).sum() for c in ep["cans"]))


