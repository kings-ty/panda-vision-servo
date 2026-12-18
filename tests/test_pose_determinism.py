"""A2 criterion 7: same Observation and seed give bit-identical estimates."""
from panda_core.perception.model import load_reference
from panda_core.perception.pose import PoseConfig, PoseEstimator


def test_same_estimate_twice(scene):
    scene.reset(1001, "pre_grasp")
    obs = scene.observe()
    for init in ("plane_prior", "fpfh"):
        a = PoseEstimator(PoseConfig(init=init), load_reference("decimated")).estimate(obs)
        b = PoseEstimator(PoseConfig(init=init), load_reference("decimated")).estimate(obs)
        assert a.T_world_obj.tobytes() == b.T_world_obj.tobytes(), init
        assert a.confidence == b.confidence


def test_same_estimate_twice_noisy_depth(scene):
    """Gaussian depth noise made the multithreaded plane RANSAC differ between runs (A3)."""
    import dataclasses

    import numpy as np
    est = PoseEstimator(PoseConfig(), load_reference("decimated"))
    for seed in (1000, 1001, 1002):
        scene.reset(seed, "pre_grasp")
        obs = scene.observe()
        rng = np.random.default_rng(seed)
        noisy = dataclasses.replace(obs, depth=obs.depth + rng.normal(0, 0.002, obs.depth.shape)
                                    .astype(obs.depth.dtype))
        Ts = [est.estimate(noisy).T_world_obj.tobytes() for _ in range(3)]
        assert len(set(Ts)) == 1, seed
