"""Observation-level conditions for the A3 harness (docs/track-a/A3.md).

Each function returns a new Observation and leaves the input untouched. They take the
Observation and a seed; occlude also takes the object's segmentation mask, only to size the
occluder (evaluation side; the estimator still sees only the returned Observation).
"""
import dataclasses

import numpy as np

from ..types import Observation

OCCLUDER_RGB = (128, 128, 128)
OCCLUDER_GAP = 0.05     # m, the plate floats this far in front of the nearest object pixel it covers


def _valid(depth):
    return np.isfinite(depth) & (depth > 0)


def depth_noise(obs: Observation, sigma: float, dropout: float, seed: int) -> Observation:
    """Gaussian noise (sigma, m, constant over depth) on valid pixels, then a share `dropout` of
    the valid pixels set to 0, the invalid-depth value a sensor reports."""
    rng = np.random.default_rng(seed)
    depth = obs.depth.copy()
    ok = _valid(depth)
    if sigma > 0:
        depth[ok] += rng.normal(0.0, sigma, int(ok.sum())).astype(depth.dtype)
    if dropout > 0:
        drop = ok & (rng.random(depth.shape) < dropout)
        depth[drop] = 0.0
    return dataclasses.replace(obs, depth=depth)


def _rect(cy, cx, h, w, shape):
    y0, y1 = int(round(cy - h / 2)), int(round(cy + h / 2))
    x0, x1 = int(round(cx - w / 2)), int(round(cx + w / 2))
    return max(y0, 0), min(y1, shape[0]), max(x0, 0), min(x1, shape[1])


def occlude(obs: Observation, fraction: float, seed: int, object_mask: np.ndarray):
    """Grey rectangle over the object covering `fraction` of its mask, in RGB and depth.

    Centre: a random object pixel; aspect ratio uniform in [0.5, 2]; size found by bisection.
    Returns (observation, achieved fraction).
    """
    if fraction <= 0 or not object_mask.any():
        return obs, 0.0
    rng = np.random.default_rng(seed)
    vs, us = np.nonzero(object_mask)
    i = rng.integers(len(vs))
    cy, cx = float(vs[i]), float(us[i])
    aspect = rng.uniform(0.5, 2.0)
    total = object_mask.sum()

    def cover(scale):
        y0, y1, x0, x1 = _rect(cy, cx, scale * aspect, scale, object_mask.shape)
        return object_mask[y0:y1, x0:x1].sum() / total

    lo, hi = 0.0, 2.0 * max(object_mask.shape)
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cover(mid) < fraction else (lo, mid)
    y0, y1, x0, x1 = _rect(cy, cx, hi * aspect, hi, object_mask.shape)
    rgb, depth = obs.rgb.copy(), obs.depth.copy()
    patch, obj = depth[y0:y1, x0:x1], object_mask[y0:y1, x0:x1] & _valid(depth[y0:y1, x0:x1])
    plate = max(float(patch[obj].min()) - OCCLUDER_GAP, 0.02) if obj.any() else 0.02
    # A plate at depth `plate`: it hides what is behind it; anything nearer (the fingers) stays.
    front = ~_valid(patch) | (patch > plate)
    rgb[y0:y1, x0:x1][front] = OCCLUDER_RGB
    patch[front] = plate
    achieved = float(object_mask[y0:y1, x0:x1].sum() / total)
    return dataclasses.replace(obs, rgb=rgb, depth=depth), achieved
