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
