"""B1 stage 1: the mass estimator and the tau_ext sensor model (docs/track-b/B1.md)."""
import mujoco
import numpy as np
import pytest

from panda_core.control import ArmIK
from panda_core.estimation import MassProbe, TorqueNoise, fit_mass, tcp_weight_regressor
from panda_core.sim import ARM_POSES, SimScene
from panda_core.sim.robot import SimRobot


@pytest.fixture(scope="module")
def scene():
    s = SimScene()
    yield s
    s.close()


def test_fit_recovers_synthetic_mass(scene):
    ik = ArmIK(scene.model)
    regs = np.array([tcp_weight_regressor(ik, np.array(ARM_POSES["lower"]) + 0.01 * k) for k in range(20)])
    m, se = fit_mass(0.37 * regs, regs)
    assert m == pytest.approx(0.37, abs=1e-12) and se == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(0)
    m, se = fit_mass(0.37 * regs + rng.normal(0, 0.1, regs.shape), regs)
    assert abs(m - 0.37) < 4 * se + 0.01


def test_regressor_matches_physics(scene):
    """J_pᵀ(0,0,g) at the TCP equals the torques of a 1 kg force applied there (mj_applyFT)."""
    ik = ArmIK(scene.model)
    q = np.array(ARM_POSES["pre_grasp"])
    a = tcp_weight_regressor(ik, q)
    m, d = ik.m, ik.d
    p, _ = ik.fk(q)
    mujoco.mj_comPos(m, d)
    qfrc = np.zeros(m.nv)
    mujoco.mj_applyFT(m, d, np.array([0, 0, -9.81]), np.zeros(3), p, ik.hand, qfrc)
    # holding a weight takes the opposite of the torque the weight applies
    assert np.allclose(a, -qfrc[ik.dof], atol=1e-9)


def test_noise_reproducible_and_once_per_tick():
    a, b = TorqueNoise(0.1, 0.5, seed=3), TorqueNoise(0.1, 0.5, seed=3)
    x = [a(0.01 * k) for k in range(5)]
    assert all(np.array_equal(u, b(0.01 * k)) for k, u in enumerate(x))
    assert np.array_equal(a(0.04), x[4])                    # read twice in one tick: same value
    assert not np.array_equal(x[0], x[1])
    clean = TorqueNoise()
    assert not clean(0.0).any()


def test_robot_noise_off_by_default(scene):
    r = SimRobot(scene)
    assert r.torque_noise is None
    t0 = r.external_torque()
    r.torque_noise = lambda t: np.full(7, 0.25)
    assert np.allclose(r.external_torque() - t0, 0.25)


def test_probe_ignores_other_states_and_resets_per_attempt():
    class Ctl:
        state, attempt, _t0 = "LIFT_SETTLE", 0, 0.0

        class robot:
            time = 1.0

            @staticmethod
            def q():
                return np.array(ARM_POSES["lower"])

            @staticmethod
            def external_torque():
                return np.ones(7)
    s = SimScene()
    Ctl.ik = ArmIK(s.model)
    p = MassProbe()
    p(Ctl)
    Ctl.state = "TRANSPORT"
    p(Ctl)
    assert len(p.taus) == 1
    Ctl.state, Ctl.attempt = "LIFT_SETTLE", 1
    p(Ctl)
    assert len(p.taus) == 1 and p.attempt == 1
    s.close()


def test_moving_regression_reduces_to_static_when_still(scene):
    from panda_core.estimation import moving_regression
    ik = ArmIK(scene.model)
    q = np.tile(np.array(ARM_POSES["lower"]), (10, 1))
    tau = np.ones((10, 7))
    tc, rg = moving_regression(ik, q, tau, 0.01)
    assert np.allclose(tc, tau)
    assert np.allclose(rg, tcp_weight_regressor(ik, q[0]))


def test_tare_hold_off_by_default():
    from panda_core.grasp import GraspConfig
    assert GraspConfig().tare_s == 0.0


def test_mass_matrix_matches_the_simulator(scene):
    # regression (ARM step 3b, 2026-12-30): mass_matrix returned zeros under MuJoCo 3.3 (mj_crb
    # no longer fills qM), so every inertia compensation was 0
    import mujoco
    import numpy as np

    from panda_core.control.ik import ArmIK
    from panda_core.estimation import mass_matrix
    m, d = scene.model, scene.data
    ik = ArmIK(m)
    q = d.qpos[ik.qadr].copy()
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full, d.qM)
    assert np.abs(mass_matrix(ik, q) - full[np.ix_(ik.dof, ik.dof)]).max() < 1e-3
    assert np.all(np.diag(mass_matrix(ik, q)) > 0.1)
