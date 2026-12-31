"""Fixed offline pool. One sampling unit is one complete training window."""
import numpy as np
import torch
if __package__:
    from .samplers import DynamicImageSampler
else:
    from samplers import DynamicImageSampler


def build(strategy, ids, tags, observed, seed):
    """Tags are verified binary training metadata, never evaluation outcomes."""
    if len(set(ids)) != len(ids):
        raise ValueError("Window IDs must be unique")
    tags, observed = map(np.asarray, (tags, observed))
    if tags.ndim != 2 or tags.shape != observed.shape or len(tags) != len(ids):
        raise ValueError("Expected matching [windows, tags] arrays")
    if not np.isin(tags, [0, 1]).all() or not np.isin(observed, [0, 1]).all():
        raise ValueError("Use binary tags and explicit observation masks")
    if not observed.any() and strategy in ("F0", "F1"):
        # A single known constant tag gives equal base weights for untagged data.
        tags = observed = np.ones((len(ids), 1))
    sampler = DynamicImageSampler(strategy, tags, observed, ids, seed,
                               dict(temperature=0.5, exploration=0.2,
                                    ema_decay=0.9, max_probability_ratio=20))
    # Every window has a valid action target, even when its category is unknown.
    sampler.eligible = np.ones(len(ids), dtype=bool)
    return sampler


def record(sampler, indices, losses, valid):
    """Call once per batch. Losses are detached, unreduced per-window objectives."""
    idx = torch.as_tensor(indices).cpu().numpy()
    values = losses.detach().cpu().numpy()
    keep = valid.detach().cpu().numpy().astype(bool)
    if idx.shape != values.shape or idx.shape != keep.shape or idx.ndim != 1:
        raise ValueError("Expected one index, loss and validity flag per window")
    if not np.isfinite(values[keep]).all() or (values[keep] < 0).any():
        raise ValueError("Difficulty must be finite and nonnegative")
    if not hasattr(sampler, "loss_sum"):
        sampler.loss_sum = np.zeros(len(sampler))
        sampler.visits = np.zeros(len(sampler), dtype=int)
    np.add.at(sampler.loss_sum, idx[keep], values[keep])
    np.add.at(sampler.visits, idx[keep], 1)


def finish_epoch(sampler):
    """Call before saving sampler.state_dict() at the epoch boundary."""
    current = sampler.update_epoch(sampler.loss_sum, sampler.visits)
    sampler.loss_sum.fill(0)
    sampler.visits.fill(0)
    return dict(loss=current, ema=sampler.ema.copy(), counts=sampler.frequency.copy(),
                probabilities=sampler.prob_used.copy(),
                ess=1 / np.square(sampler.prob_used).sum())
