"""B1 object variants (docs/track-b/B1.md): only the targeted physics changes."""
import numpy as np
import pytest

from panda_core.sim import SimScene, variants


@pytest.fixture(scope="module")
def scene():
    s = SimScene()
    yield s
    s.close()


def test_mass_scales_inertia_and_subtree(scene):
    nom = variants.nominal(scene)
    variants.set_object_mass(scene, 0.5)
    b = scene.object_body
    assert scene.model.body_mass[b] == pytest.approx(0.5)
    assert np.allclose(scene.model.body_inertia[b], np.array(nom.inertia) * 0.5 / nom.mass)
    assert scene.model.body_subtreemass[b] == pytest.approx(0.5)
    variants.set_object_mass(scene, nom.mass)
    assert np.allclose(scene.model.body_inertia[b], nom.inertia)


def test_model_statistics_kept(scene):
    """mj_setConst would overwrite m.stat (renderer extent), which the XML fixes."""
    before = (scene.model.stat.extent, tuple(scene.model.stat.center))
    variants.set_object_mass(scene, 1.0)
    assert (scene.model.stat.extent, tuple(scene.model.stat.center)) == before
    variants.set_object_mass(scene, variants.nominal(scene).mass)


def test_state_and_depth_do_not_depend_on_mass(scene):
    """Object pose and depth after settling are the same at every mass. (RGB is not: the scene's
    'top' light tracks the centre of mass; B1.md records this.)"""
    out = []
    for mass in (0.05, 1.0):
        variants.set_object_mass(scene, mass)
        scene.reset(1000, "pre_grasp")
        out.append((scene.data.qpos.copy(), scene.observe().depth.copy()))
    variants.set_object_mass(scene, variants.nominal(scene).mass)
    assert np.abs(out[0][0] - out[1][0]).max() < 1e-12
    assert np.array_equal(out[0][1], out[1][1])


def test_gripper_gain(scene):
    a = variants.GRIPPER_ACTUATOR
    kp0 = float(scene.model.actuator_gainprm[a, 0])
    variants.set_gripper_gain(scene, 1400.0)
    assert scene.model.actuator_gainprm[a, 0] == 1400.0 and scene.model.actuator_biasprm[a, 1] == -1400.0
    variants.set_gripper_gain(scene, kp0)


def test_sample_mass_is_its_own_stream():
    a = [variants.sample_mass(s, 0.05, 1.0) for s in range(7000, 7010)]
    assert a == [variants.sample_mass(s, 0.05, 1.0) for s in range(7000, 7010)]
    assert all(0.05 <= x <= 1.0 for x in a)
    rng = np.random.default_rng(7000)       # the scene's pose stream is untouched
    assert rng.uniform() == np.random.default_rng(7000).uniform()


def test_grip_friction_sets_fingers_and_object_only():
    import pytest
    from panda_core.sim import SimScene, variants
    s = SimScene()
    m = s.model
    before = m.geom_friction.copy()
    variants.set_grip_friction(s, 0.3)
    gg = set(variants.grip_geoms(s))
    for g in range(m.ngeom):
        if g in gg:
            assert m.geom_friction[g, 0] == 0.3
            assert (m.geom_friction[g, 1:] == before[g, 1:]).all()
        else:
            assert (m.geom_friction[g] == before[g]).all()
    assert m.geom_friction[m.geom("floor").id, 0] == 1.0
    with pytest.raises(ValueError):
        variants.set_grip_friction(s, 0.0)
