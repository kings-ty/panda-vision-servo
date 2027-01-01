"""ARM step 5b (docs/arm/S5.md): mixed objects, two bins."""
import mujoco
import numpy as np
import pytest

from panda_core.eval import mixed


@pytest.fixture(scope="module")
def scene():
    return mixed.make_scene()


def test_objects_built_with_their_shape(scene):
    m = scene.model
    for c, g in zip(scene.cans, scene.can_geoms):
        want = mujoco.mjtGeom.mjGEOM_BOX if c.shape == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
        assert m.geom_type[g] == want
        assert m.body_mass[m.geom_bodyid[g]] == pytest.approx(c.mass)
        if c.shape == "box":
            np.testing.assert_allclose(m.geom_size[g], [c.half_x, c.radius, c.height / 2])
    assert {c.kind for c in scene.cans} == set(mixed.RULE)
    assert all(sum(c.kind == k for c in scene.cans) == 2 for k in mixed.RULE)


@pytest.mark.parametrize("seed", [9000, 9001, 9017, 9700])
def test_layout_in_area_upright_and_spaced(scene, seed):
    scene.reset(seed, "home")
    (cx, cy), (hx, hy) = mixed.AREA
    xy = [scene.can_pose(i)[:2, 3] for i in range(len(scene.cans))]
    for i, c in enumerate(scene.cans):
        assert abs(xy[i][0] - cx) <= hx + 1e-3 and abs(xy[i][1] - cy) <= hy + 1e-3
        assert scene.can_pose(i)[2, 2] > np.cos(np.radians(2))
        for j in range(i):
            gap = np.linalg.norm(xy[i] - xy[j]) - c.bound_r - scene.cans[j].bound_r
            assert gap >= mixed.MIN_GAP - 0.005      # settling may move an object a few mm


def test_pick_order_tallest_first_no_cubes(scene):
    scene.reset(9000, "home")
    order = mixed.pick_order(scene)
    kinds = [scene.cans[i].kind for i in order]
    assert "cube" not in kinds and len(order) == 6
    hs = [scene.cans[i].height for i in order]
    assert hs == sorted(hs, reverse=True)
    start = [scene.can_pose(i)[:2, 3] for i in range(len(scene.cans))]
    assert all(mixed.release_base(scene, i, mixed.RULE[scene.cans[i].kind], start) is None for i in order)


def test_one_episode_sorts_everything(scene):
    r = mixed.run_mixed_episode(scene, 9002, 1.0)
    out = {o["obj"]: o["outcome"] for o in r["objects"]}
    assert all(v == ("stayed" if k.startswith("cube") else "sorted") for k, v in out.items()), out
    assert not r["sim_unstable"]
    blue = [o for o in r["objects"] if o["kind"] in ("bottle", "carton")]
    assert all(o["where"] == "bin_blue" for o in blue)
    assert all(o["where"] == "bin_green" for o in r["objects"] if o["kind"] == "can")
