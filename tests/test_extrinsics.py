"""A1 criterion 3: T_world_cam is MuJoCo's camera pose in the optical convention."""
import numpy as np

from panda_core import checks


def test_optical_frame(scene):
    scene.reset(0, "pre_grasp")
    obs = scene.observe()
    T = obs.T_world_cam
    c = scene.cam_id
    R_mj = scene.data.cam_xmat[c].reshape(3, 3)
    assert np.abs(T[:3, 3] - scene.data.cam_xpos[c]).max() <= 1e-9
    assert np.abs(T[:3, 2] - (-R_mj[:, 2])).max() <= 1e-9   # optical +z = MuJoCo -z
    assert np.abs(T[:3, 1] - (-R_mj[:, 1])).max() <= 1e-9   # optical +y = MuJoCo -y (down)
    assert np.abs(T[:3, 0] - R_mj[:, 0]).max() <= 1e-9
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)


def test_object_origin_projects_into_mask(scene):
    for seed in range(5):
        for pose in ["home", "pre_grasp", "lower"]:
            scene.reset(seed, pose)
            obs = scene.observe()
            mask = scene.segmentation()
            (u, v), z = checks.project(obs, scene.gt_object_pose().T_world_obj[:3, 3])
            u0, v0, u1, v1 = checks.mask_bbox(mask)
            assert z > 0 and u0 <= u <= u1 and v0 <= v <= v1, (seed, pose)


def _offset(scene, obs):
    return checks.silhouette_offset_px(scene, obs, scene.segmentation())


def test_silhouette_matches(scene):
    """Criterion 3b: whole-object views; the STL projected with GT, K and T covers the mask."""
    for seed in range(3):
        for pose in ["home", "pre_grasp"]:
            scene.reset(seed, pose)
            assert _offset(scene, scene.observe()) <= 0.1, (seed, pose)


def test_silhouette_negative_controls(scene):
    """A 5 mm lateral camera offset and a 1 degree fovy error must both fail 3b."""
    import dataclasses

    from panda_core.sim import intrinsics_from_fovy
    for seed in range(3):
        for pose in ["home", "pre_grasp"]:
            scene.reset(seed, pose)
            obs = scene.observe()
            T = obs.T_world_cam.copy()
            T[:3, 3] += T[:3, 0] * 0.005
            assert _offset(scene, dataclasses.replace(obs, T_world_cam=T)) > 0.1
            bad = dataclasses.replace(obs, intrinsics=intrinsics_from_fovy(640, 480, 61.0))
            assert _offset(scene, bad) > 0.1
