"""A1 criterion 2: K and the depth convention match MuJoCo's renderer."""
import numpy as np

from panda_core import checks
from panda_core.sim import intrinsics_from_fovy


def test_intrinsics_formula():
    k = intrinsics_from_fovy(640, 480, 60.0)
    assert np.isclose(k.fy, 240 / np.tan(np.radians(30)))
    assert (k.fx, k.cx, k.cy) == (k.fy, 320, 240)


def test_depth_is_optical_z(scene):
    for pose in ["home", "pre_grasp", "lower"]:
        scene.reset(3, pose)
        obs = scene.observe()
        err_z, err_len = checks.depth_vs_ray(scene, obs, n=200, seed=3)
        assert len(err_z) >= 150
        assert np.median(err_z) * 1e3 <= 0.5
        assert np.median(err_len) * 1e3 > 0.5   # reading depth as ray length must fail



# A 1 degree fovy error is not caught by this check: on smooth surfaces the ray from the wrong
# pixel direction lands on nearly the same depth. test_extrinsics.test_silhouette_negative_controls
# covers it.
