"""B1 stage 3: pad sensor, its noise, and the shear-drop probe."""
import mujoco
import numpy as np

from panda_core.estimation.friction import SlipProbe, TactileNoise
from panda_core.eval import creep
from panda_core.eval.creep import Solver
from panda_core.sim import SimScene, variants


def test_tactile_matches_pad_contacts_and_is_off_by_default():
    s = SimScene()
    robot, ctl, meter, _ = creep._grasp_to_hold(s, 7000, 0.3, 1400, Solver("e", cone="elliptic", noslip=5))
    assert robot.tactile_noise is None
    tac = robot.tactile()
    fn, ft = meter.forces()                      # finger-object contacts, evaluation side
    assert tac.shape == (2, 2) and (tac[:, 0] > 0).all()
    assert np.isclose(tac[:, 0].sum(), fn) and np.isclose(tac[:, 1].sum(), ft)


def test_tactile_noise_reproducible_and_once_per_tick():
    a, b = TactileNoise(0.1, seed=3), TactileNoise(0.1, seed=3)
    assert np.array_equal(a(0.01), b(0.01))
    assert np.array_equal(a(0.01), a(0.01))
    assert not np.array_equal(a(0.01), a(0.02))
    assert not TactileNoise(0.0, seed=3)(0.5).any()


class _FakeRobot:
    """Hanging object of weight W, pads with friction mu: shear = min(W, mu * squeeze)."""
    def __init__(self, W, mu, kp):
        self.W, self.mu, self.kp, self.time, self.target = W, mu, kp, 0.0, 0.0

    def finger(self):
        return 0.02

    def tactile(self):
        fn = self.kp * max(self.finger() - self.target, 0.0)
        ft = min(self.W, self.mu * fn)
        return np.array([[fn / 2, ft / 2], [fn / 2, ft / 2]])


class _Ctl:
    def __init__(self, robot):
        self.robot = robot


def test_probe_finds_mu_on_a_synthetic_shear_drop():
    for mu in (0.3, 0.6, 1.0):
        r = _FakeRobot(W=3.0, mu=mu, kp=1400.0)
        p = SlipProbe(kp=1400.0, drop_abs_N=0.1)
        c = _Ctl(r)
        while not p.done:
            r.target = p.grip(c)
            r.time += 0.01
        assert p.reason == "slip" and abs(p.mu_hat - mu) < 1e-6


def test_probe_reports_no_slip_and_resets():
    r = _FakeRobot(W=0.0, mu=1.0, kp=1400.0)       # nothing to hold: shear never drops
    p = SlipProbe(kp=1400.0, drop_abs_N=0.1, max_s=1.0)
    c = _Ctl(r)
    while not p.done:
        r.target = p.grip(c)
        r.time += 0.01
    assert p.reason == "no_slip" and p.mu_hat is None
    p.reset()
    assert not p.done and p.t0 is None


def test_machine_runs_probe_then_regrips():
    from panda_core.grasp import GraspConfig, PoseGrasp
    from panda_core.sim.robot import SimRobot
    from panda_core.types import PoseEstimate
    s = SimScene()
    variants.set_gripper_gain(s, 1400)
    variants.set_grip_friction(s, 0.5)
    s.model.opt.noslip_iterations = 0
    s.reset(7000, "home")
    s.model.opt.noslip_iterations = 5
    s.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    robot = SimRobot(s)
    robot.open_fingers_now()
    est = lambda obs: PoseEstimate(s.gt_object_pose().T_world_obj, 1.0, True, "gt", obs.stamp)
    ctl = PoseGrasp(robot, est, GraspConfig())
    ctl.probe = SlipProbe(kp=1400.0, drop_abs_N=0.1)
    seen = []
    ctl.tick_hooks.append(lambda c: seen.append(c.state) if not seen or seen[-1] != c.state else None)
    ctl.start()
    for _ in range(3000):
        if not ctl.step() or ctl.state == "TRANSPORT":
            break
    assert seen[seen.index("PROBE") + 1] == "REGRIP"
    assert ctl.probe.reason == "slip" and abs(ctl.probe.mu_hat - 0.5) < 0.05
    assert ctl.state == "TRANSPORT"


def test_gate_rejects_an_early_transient_dip():
    class Dip(_FakeRobot):
        def tactile(self):
            out = super().tactile()
            if 0.15 <= self.time < 0.25:        # a shear dip while the squeeze is still high
                out[:, 1] *= 0.5
            return out
    for gate, expect_mu in ((0.0, None), (0.1, 0.5)):
        r = Dip(W=1.0, mu=0.5, kp=1400.0)
        p = SlipProbe(kp=1400.0, drop_abs_N=0.1, mu_min=gate)
        c = _Ctl(r)
        while not p.done:
            r.target = p.grip(c)
            r.time += 0.01
        if expect_mu is None:
            assert p.mu_hat < 0.1                # fooled without the gate
        else:
            assert p.rejected >= 1 and abs(p.mu_hat - expect_mu) < 1e-6
