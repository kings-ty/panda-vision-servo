"""L2: dataset (episode split, windows, manifest), the grip MLP, and the trainer with the Open Images
samplers (panda_core.learning.oi, unchanged). Needs torch (extra [learning]).

One sampling unit is one window: the last H observations before a command (padded with the can's
first observation), the target is that command's finger target and lift-trigger label. The window's
tag is the expert phase of the command (metadata for F2 only; never a policy input).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .demo import FEAT, OPEN
from .oi import adapter

H = 10
SPLIT = (0.70, 0.15, 0.15)
SPLIT_SEED = 20261231


# --- data -----------------------------------------------------------------------------------------
def save_episode(path: Path, ep: dict):
    arr = {}
    for i, c in enumerate(ep["cans"]):
        for k in ("obs_pre", "grip", "trig", "phase", "attempt", "t"):
            arr[f"c{i}_{k}"] = c[k]
    np.savez_compressed(path, **arr)


def load_episode(path: Path):
    z = np.load(path, allow_pickle=False)
    n = len({k.split("_")[0] for k in z.files})
    return [{k: z[f"c{i}_{k}"] for k in ("obs_pre", "grip", "trig", "phase", "attempt", "t")} for i in range(n)]


def split_seeds(seeds):
    s = sorted(seeds)
    p = np.random.default_rng(SPLIT_SEED).permutation(len(s))
    n_tr, n_va = round(SPLIT[0] * len(s)), round(SPLIT[1] * len(s))
    pick = lambda a: sorted(int(s[j]) for j in a)
    return dict(train=pick(p[:n_tr]), val=pick(p[n_tr:n_tr + n_va]), test=pick(p[n_tr + n_va:]))


class Windows:
    """All valid windows of a set of episodes, as arrays."""

    def __init__(self, demo_dir: Path, seeds):
        obs, grip, trig, phase, ids, hist, ep = [], [], [], [], [], [], []
        base = 0
        for s in seeds:
            for i, c in enumerate(load_episode(Path(demo_dir) / f"{s}.npz")):
                n = len(c["grip"])
                valid = ~np.isnan(c["obs_pre"]).any(1)
                first = int(np.argmax(valid))
                ks = np.arange(n)
                h = np.clip(ks[:, None] + np.arange(-H + 1, 1)[None], first, None) + base
                keep = valid
                obs.append(np.where(valid[:, None], c["obs_pre"], 0.0))
                grip.append(c["grip"][keep]); trig.append(c["trig"][keep]); phase.append(c["phase"][keep])
                hist.append(h[keep]); ep.append(np.full(keep.sum(), s))
                ids += [f"{s}:{i}:{k}" for k in ks[keep]]
                base += n
        self.obs = np.concatenate(obs).astype(np.float32)
        self.grip = np.concatenate(grip).astype(np.float32)
        self.trig = np.concatenate(trig).astype(np.float32)
        self.phase = np.concatenate(phase)
        self.hist = np.concatenate(hist)
        self.episode = np.concatenate(ep)
        self.ids = ids
        self.seeds = list(seeds)

    def __len__(self):
        return len(self.ids)

    def ids_sha256(self):
        return hashlib.sha256("\n".join(sorted(self.ids)).encode()).hexdigest()


class Norm:
    def __init__(self, mean, std, g_mean, g_std):
        self.mean, self.std, self.g_mean, self.g_std = (np.asarray(mean, np.float32), np.asarray(std, np.float32),
                                                         float(g_mean), float(g_std))

    @classmethod
    def fit(cls, w: Windows):
        rows = np.unique(w.hist[:, -1])                 # each observation once
        o = w.obs[rows]
        return cls(o.mean(0), np.maximum(o.std(0), 1e-6), w.grip.mean(), max(w.grip.std(), 1e-6))

    def x(self, w: Windows, idx):
        return ((w.obs[w.hist[idx]] - self.mean) / self.std).reshape(len(idx), -1)

    def to_dict(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist(), g_mean=self.g_mean, g_std=self.g_std)


# --- policy ---------------------------------------------------------------------------------------
class GripMLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(H * FEAT, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)


def per_window_loss(out, g, t):
    """Huber on the normalised finger target plus BCE on the lift trigger, per window."""
    return (nn.functional.huber_loss(out[:, 0], g, reduction="none", delta=1.0)
            + nn.functional.binary_cross_entropy_with_logits(out[:, 1], t, reduction="none"))


class NumpyPolicy:
    """The trained MLP in numpy float32, for rollouts in worker processes (no torch needed)."""

    def __init__(self, d: dict):
        self.W = [np.asarray(d[f"W{i}"], np.float32) for i in range(3)]
        self.b = [np.asarray(d[f"b{i}"], np.float32) for i in range(3)]
        self.norm = Norm(d["mean"], d["std"], float(d["g_mean"]), float(d["g_std"]))

    @classmethod
    def from_torch(cls, model: GripMLP, norm: Norm):
        lin = [m for m in model.net if isinstance(m, nn.Linear)]
        d = {f"W{i}": l.weight.detach().numpy().T for i, l in enumerate(lin)}
        d.update({f"b{i}": l.bias.detach().numpy() for i, l in enumerate(lin)})
        d.update(mean=norm.mean, std=norm.std, g_mean=norm.g_mean, g_std=norm.g_std)
        return cls(d), d

    def __call__(self, window, k=None):
        x = ((np.asarray(window, np.float32) - self.norm.mean) / self.norm.std).reshape(-1)
        for i in range(2):
            x = np.maximum(x @ self.W[i] + self.b[i], 0)
        y = x @ self.W[2] + self.b[2]
        g = float(y[0]) * self.norm.g_std + self.norm.g_mean
        return float(np.clip(g, 0.0, OPEN)), float(1 / (1 + np.exp(-float(y[1]))))


# --- training -------------------------------------------------------------------------------------
def phase_tags(train: Windows):
    vocab = sorted(set(train.phase.tolist()))
    tags = np.zeros((len(train), len(vocab)), np.int8)
    tags[np.arange(len(train)), [vocab.index(p) for p in train.phase]] = 1
    return vocab, tags


def make_sampler(strategy, train: Windows, seed):
    vocab, tags = phase_tags(train)
    return adapter.build(strategy, train.ids, tags, tags.copy(), seed), vocab


def _rng_state():
    return dict(torch=torch.get_rng_state())


class Trainer:
    def __init__(self, strategy, train: Windows, val: Windows, seed, lr=1e-3, batch=256):
        self.strategy, self.train_w, self.val_w, self.seed, self.batch = strategy, train, val, seed, batch
        torch.manual_seed(seed)
        self.model = GripMLP()
        self.norm = Norm.fit(train)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.sampler, self.vocab = make_sampler(strategy, train, seed)
        self.epoch, self.steps = 0, 0
        self.Xg = torch.as_tensor((train.grip - self.norm.g_mean) / self.norm.g_std)
        self.Xt = torch.as_tensor(train.trig)

    def run_epoch(self):
        w = self.train_w
        idx = self.sampler.draw(getattr(self, "draw_n", None) or len(w))   # L2-G: fixed draws per epoch
        self.model.train()
        tot = 0.0
        for b in range(0, len(idx), self.batch):
            j = idx[b:b + self.batch]
            x = torch.as_tensor(self.norm.x(w, j))
            out = self.model(x)
            lw = per_window_loss(out, self.Xg[j], self.Xt[j])
            loss = lw.mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.steps += 1
            tot += float(loss) * len(j)
            adapter.record(self.sampler, j, lw.detach(), torch.ones(len(j), dtype=torch.bool))
        st = adapter.finish_epoch(self.sampler)
        self.epoch += 1
        counts = np.bincount(idx, minlength=len(w))
        drawn_phase = {p: float((w.phase[idx] == p).mean()) for p in self.vocab}
        prob_phase = {p: float(st["probabilities"][w.phase == p].sum()) for p in self.vocab}
        return dict(epoch=self.epoch, optimizer_steps=self.steps, train_loss=tot / len(idx), ess=float(st["ess"]),
                    ess_frac=float(st["ess"]) / len(w), unique_windows=int((counts > 0).sum()),
                    unique_window_frac=float((counts > 0).mean()), max_repeat=int(counts.max()),
                    unique_episodes=int(len(np.unique(w.episode[idx]))), draw_share_by_phase=drawn_phase,
                    prob_mass_by_phase=prob_phase, idx_sha256=hashlib.sha256(idx.tobytes()).hexdigest())

    @torch.no_grad()
    def evaluate(self, w: Windows):
        """Validation loss overall and per phase; finger-target MAE in mm per phase."""
        self.model.eval()
        out, lw = [], []
        for b in range(0, len(w), 4096):
            j = np.arange(b, min(b + 4096, len(w)))
            o = self.model(torch.as_tensor(self.norm.x(w, j)))
            g = torch.as_tensor((w.grip[j] - self.norm.g_mean) / self.norm.g_std)
            lw.append(per_window_loss(o, g, torch.as_tensor(w.trig[j])).numpy())
            out.append(o.numpy())
        out, lw = np.concatenate(out), np.concatenate(lw)
        g_hat = np.clip(out[:, 0] * self.norm.g_std + self.norm.g_mean, 0, OPEN)
        err = np.abs(g_hat - w.grip) * 1e3
        trig_ok = ((out[:, 1] > 0) == (w.trig > 0.5))
        by = {}
        for p in sorted(set(w.phase.tolist())):
            m = w.phase == p
            by[p] = dict(n=int(m.sum()), loss=float(lw[m].mean()), grip_mae_mm=float(err[m].mean()),
                         trig_acc=float(trig_ok[m].mean()))
        return dict(loss=float(lw.mean()), grip_mae_mm=float(err.mean()), trig_acc=float(trig_ok.mean()), by_phase=by)

    def state(self):
        """A deep copy (the live state dicts are references that later steps would change)."""
        return copy.deepcopy(dict(model=self.model.state_dict(), opt=self.opt.state_dict(), sampler=self.sampler.state_dict(),
                    rng=_rng_state(), epoch=self.epoch, steps=self.steps, strategy=self.strategy, seed=self.seed))

    def load(self, st):
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.sampler.load_state_dict(st["sampler"])
        torch.set_rng_state(st["rng"]["torch"])
        self.epoch, self.steps = st["epoch"], st["steps"]

    def export(self):
        return NumpyPolicy.from_torch(self.model, self.norm)[1]


def save_npz(path, d):
    np.savez(path, **{k: np.asarray(v) for k, v in d.items()})


def load_npz(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float))
