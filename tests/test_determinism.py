"""A1 criterion 4: the same seed gives bit-identical observations and ground truth."""
import numpy as np


def test_same_seed_same_bits(scene):
    out = []
    for _ in range(2):
        scene.reset(7, "pre_grasp")
        obs = scene.observe()
        out.append((obs.rgb.copy(), obs.depth.copy(), scene.gt_object_pose().T_world_obj.copy()))
    for a, b in zip(*out):
        assert a.tobytes() == b.tobytes()


def test_different_seed_differs(scene):
    scene.reset(1)
    a = scene.gt_object_pose().T_world_obj.copy()
    scene.reset(2)
    assert not np.array_equal(a, scene.gt_object_pose().T_world_obj)


def _view(s, seed, arm):
    s.reset(seed, arm)
    o = s.observe()
    return o.rgb.copy(), o.depth.copy(), s.segmentation().copy()


def test_observation_independent_of_history(scene):
    """A seed's observation must not depend on what the scene rendered before (found in A3:
    the first RGB render of a new SimScene differed). Compares a brand-new scene's first view,
    the shared scene after an unrelated view, and the shared scene after the same view."""
    from panda_core.sim import SimScene
    fresh = SimScene()
    try:
        a = _view(fresh, 4000, "pre_grasp")
    finally:
        fresh.close()
    _view(scene, 0, "lower")
    b = _view(scene, 4000, "pre_grasp")
    c = _view(scene, 4000, "pre_grasp")
    for x, y, z in zip(a, b, c):
        assert x.tobytes() == y.tobytes() == z.tobytes()
