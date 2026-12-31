"""Replacement samplers for Phase 8. Probabilities are over the fixed train pool."""
import numpy as np
import torch
from torch.utils.data import Sampler


def label_aware_weights(values, masks, eligible):
    """Equalise exposure across observed class/polarity strata; multi-label rows sum contributions."""
    values = np.asarray(values, dtype=np.int8)
    masks = np.asarray(masks, dtype=np.int8)
    eligible = np.asarray(eligible, dtype=bool)
    weights = np.zeros(len(values), dtype=np.float64)
    strata = []
    for cls in range(values.shape[1]):
        for polarity in (0, 1):
            members = eligible & (masks[:, cls] == 1) & (values[:, cls] == polarity)
            count = int(members.sum())
            if count:
                strata.append(members)
    if not strata:
        raise ValueError("No observed class/polarity strata")
    for members in strata:
        weights[members] += 1.0 / (len(strata) * int(members.sum()))
    weights[~eligible] = 0
    return weights / weights.sum()


def capped_distribution(raw, exploration=0.2, max_ratio=20.0):
    """Blend uniform exploration, then project onto a capped probability simplex."""
    p = np.asarray(raw, dtype=np.float64).copy()
    if not len(p):
        raise ValueError("Empty sampling pool")
    p = np.maximum(p, 0)
    p = p / p.sum() if p.sum() else np.full(len(p), 1 / len(p))
    p = (1 - exploration) * p + exploration / len(p)
    cap = max_ratio / len(p)
    lo, hi = 0.0, max(1.0, cap / max(p.min(), 1e-300))
    for _ in range(80):
        scale = (lo + hi) / 2
        if np.minimum(cap, scale * p).sum() < 1:
            lo = scale
        else:
            hi = scale
    p = np.minimum(cap, hi * p)
    p /= p.sum()
    return p


class DynamicImageSampler(Sampler):
    """Epoch-boundary sampler with resumable probability and RNG state."""
    def __init__(self, strategy, values, masks, ids, seed, config):
        self.strategy = strategy
        self.ids = list(ids)
        self.values = np.asarray(values, dtype=np.float32)
        self.masks = np.asarray(masks, dtype=np.float32)
        self.eligible = self.masks.sum(1) > 0
        if len(self.ids) != len(self.values) or not self.eligible.any():
            raise ValueError("Invalid sampler pool")
        self.config = config
        self.generator = torch.Generator().manual_seed(int(seed))
        self.base = label_aware_weights(self.values, self.masks, self.eligible)
        self.ema = np.full(len(self.ids), np.nan, dtype=np.float64)
        self.frequency = np.zeros(len(self.ids), dtype=np.int64)
        self.epoch = 0
        self.prob = self._probabilities(warmup=(strategy in ("F1", "F3")))
        self.prob_used = self.prob.copy()

    def _probabilities(self, warmup=False):
        uniform = np.full(len(self.ids), 1.0 / len(self.ids), dtype=np.float64)
        if self.strategy == "F0" or (warmup and self.strategy in ("F1", "F3")):
            raw = uniform
        elif self.strategy == "F2":
            raw = self.base
        elif self.strategy in ("F1", "F3"):
            known = np.where(np.isfinite(self.ema), self.ema, np.nanmedian(self.ema[np.isfinite(self.ema)])
                             if np.isfinite(self.ema).any() else 1.0)
            known = np.maximum(known, 1e-8)
            difficulty = np.exp(np.clip(np.log(known) / float(self.config["temperature"]), -50, 50))
            eligible_uniform = self.eligible.astype(np.float64)
            eligible_uniform /= eligible_uniform.sum()
            raw = difficulty * (self.base if self.strategy == "F3" else eligible_uniform)
        else:
            raise ValueError(f"Unknown strategy {self.strategy}")
        return capped_distribution(raw, float(self.config["exploration"]),
                                   float(self.config["max_probability_ratio"]))

    def draw(self, n):
        self.prob_used = self.prob.copy()
        p = torch.as_tensor(self.prob, dtype=torch.double)
        indices = torch.multinomial(p, int(n), replacement=True, generator=self.generator).numpy()
        self.frequency += np.bincount(indices, minlength=len(self.ids))
        return indices

    def update_epoch(self, sampled_loss_sum, sampled_loss_count):
        losses = np.full(len(self.ids), np.nan, dtype=np.float64)
        valid = sampled_loss_count > 0
        losses[valid] = sampled_loss_sum[valid] / sampled_loss_count[valid]
        decay = float(self.config["ema_decay"])
        seen = valid & self.eligible
        fresh = seen & ~np.isfinite(self.ema)
        old = seen & np.isfinite(self.ema)
        self.ema[fresh] = losses[fresh]
        self.ema[old] = decay * self.ema[old] + (1 - decay) * losses[old]
        self.epoch += 1
        self.prob = self._probabilities()
        return losses

    def state_dict(self):
        return {"strategy": self.strategy, "ids": self.ids, "ema": self.ema,
                "frequency": self.frequency, "epoch": self.epoch, "prob": self.prob,
                "generator": self.generator.get_state()}

    def load_state_dict(self, state):
        if state["strategy"] != self.strategy or state["ids"] != self.ids:
            raise ValueError("Sampler checkpoint does not match config/pool")
        self.ema = np.asarray(state["ema"], dtype=np.float64)
        self.frequency = np.asarray(state["frequency"], dtype=np.int64)
        self.epoch = int(state["epoch"])
        self.prob = np.asarray(state["prob"], dtype=np.float64)
        self.prob_used = self.prob.copy()
        self.generator.set_state(state["generator"].cpu())

    def __iter__(self):
        return iter(self.draw(len(self.ids)))

    def __len__(self):
        return len(self.ids)

