"""A1 criterion 1 on 5 seeds (the full 150 observations are in scripts/a1_backprojection.py)."""
import dataclasses

import numpy as np

from panda_core import checks


def test_backprojection_on_stl_surface(scene):
    errs = []
    for seed in range(5):
        for pose in ["home", "pre_grasp", "lower"]:
            scene.reset(seed, pose)
            obs = scene.observe()
            mask = scene.segmentation()
            if mask.sum() < 200:
                continue
            e = checks.backprojection_errors(scene, obs, mask, max_points=500, seed=seed)
            assert np.median(e) * 1e3 <= 1.0, (seed, pose)
            errs.append(e)
    assert len(errs) >= 10
    assert np.percentile(np.concatenate(errs), 95) * 1e3 <= 3.0


def test_shifted_extrinsics_is_detected(scene):
    """Negative control: a 5 mm offset along the optical axis must break criterion 1.

    A lateral offset slides points along the surface and is not caught here; 3b catches it.
    """
    scene.reset(0, "pre_grasp")
    obs = scene.observe()
    T = obs.T_world_cam.copy()
    T[:3, 3] += T[:3, 2] * 0.005
    e = checks.backprojection_errors(scene, dataclasses.replace(obs, T_world_cam=T),
                                     scene.segmentation(), max_points=500)
    assert np.median(e) * 1e3 > 1.0
