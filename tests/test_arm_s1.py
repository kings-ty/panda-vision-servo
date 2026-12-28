"""ARM-style step 1 (docs/arm/S1.md): sort scene, outcome classifier, one episode."""
import mujoco
import numpy as np

from panda_core.eval.sort import classify, run_episode
from panda_core.sim import SimScene
from panda_core.sim.sort_scene import CANS, SortScene


def test_sort_scene_builds_and_a4_scene_is_unchanged():
    a4 = SimScene()
    assert a4.model.nq == 16 and a4.model.body(a4.object_body).name == "box"
    s = SortScene()
    m = s.model
    assert m.nq == 16 + 7 * (len(CANS) - 1)
    for c, b in zip(CANS, s.can_bodies):
        assert np.isclose(m.body_mass[b], c.mass)
        g = m.geom(c.name)
        assert g.type == mujoco.mjtGeom.mjGEOM_CYLINDER and np.allclose(g.size[:2], [c.radius, c.height / 2])
    for bn in s.bins:
        body = m.body(bn.name)
        assert body.jntnum == 0 and np.allclose(body.pos[:2], bn.centre)   # welded to the world


def test_reset_places_upright_non_overlapping_cans_reproducibly():
    s = SortScene()
    s.reset(9000)
    a = [s.can_pose(i).copy() for i in range(len(CANS))]
    s.reset(9000)
    assert all(np.allclose(x, s.can_pose(i)) for i, x in enumerate(a))
    for i in range(len(CANS)):
        assert a[i][2, 2] > 0.999
    assert np.linalg.norm(a[0][:2, 3] - a[1][:2, 3]) >= 2 * 0.033 + 0.03 - 1e-9


def test_classify_synthetic_final_poses():
    s = SortScene()
    s.reset(9000)
    d = s.data
    adr = s._can_qadr[0]
    for xyz, want in (((0.55, -0.30, 0.01), "sorted"), ((0.55, 0.30, 0.01), "wrong_bin"),
                      ((0.30, 0.00, 0.0), "floor"), ((0.60, 0.00, 0.0), "not_moved"),
                      ((0.55, -0.30, 0.30), "floor")):      # above the green bin: not in it
        d.qpos[adr:adr + 3] = xyz
        mujoco.mj_kinematics(s.model, d)
        assert classify(s, 0) == want, (xyz, want)


def test_one_episode_sorts_both_cans():
    s = SortScene()
    r = run_episode(s, 9000)
    assert [c["outcome"] for c in r["cans"]] == ["sorted", "sorted"] and r["score"] == 20
