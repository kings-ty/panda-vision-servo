"""ARM step 3b (docs/arm/S3b.md): slip-step grip (M1), adaptive admittance grip (M2), momentum
observer (M3). Synthetic traces for the laws, short episodes for the closed loops."""
import numpy as np

from panda_core.eval.crush import CrushTask, run_crush_episode
from panda_core.eval.grip_ctrl import AdmitGrip, SlipStep, pad_forces
from panda_core.sim.sort_scene import SortScene

KP = 1400.0


class _Robot:
    def __init__(self):
        self.tac = np.zeros((2, 3))
        self.fing = 0.03

    def tactile3(self):
        return self.tac.copy()

    def finger(self):
        return self.fing


class _Ctl:
    def __init__(self):
        self.robot, self.state = _Robot(), "CLOSE"


def _force(ctl, g):
    return KP * (ctl.robot.finger() - g)


# --- hook off by default ----------------------------------------------------------------------
def test_grip_controller_is_off_by_default():
    import inspect

    from panda_core.grasp.machine import PoseGrasp
    src = inspect.getsource(PoseGrasp.__init__)
    assert "self.grip_controller = None" in src


# --- M1 -----------------------------------------------------------------------------------
def _run_slip(trace_t, settle_t=None):
    """Feed SlipStep a SETTLE baseline then HOLD ticks of tangential z per pad; return it and
    the last commanded force."""
    rec, c = {}, _Ctl()
    s = SlipStep(rec, 15.0, KP, d_th=0.5, step=5.0)
    c.state = "CLOSE"
    s(c, 0.02)
    c.state = "SETTLE"
    for _ in range(40):
        c.robot.tac = np.array([[0.0, -7.0, settle_t or 0.0], [0.0, 7.0, settle_t or 0.0]])
        s(c, 0.02)
    c.state = "LIFT"
    g = None
    for z in trace_t:
        c.robot.tac = np.array([[0.0, -7.0, z], [0.0, 7.0, z]])
        g = s(c, 0.02)
    return s, rec, _force(c, g)


def test_slip_step_constant_tangential_gives_no_step():
    s, rec, f = _run_slip([0.2] * 50)
    assert s.steps == 0 and abs(f - 15.0) < 1e-6


def test_slip_step_jump_gives_one_step():
    s, rec, f = _run_slip([0.0] * 10 + [1.5] * 20)
    assert s.steps == 1 and abs(f - 20.0) < 1e-6 and rec["slip_first_state"] == "LIFT"


def test_slip_step_does_not_step_while_placing():
    rec, c = {}, _Ctl()
    s = SlipStep(rec, 15.0, KP, d_th=0.5, step=5.0)
    c.state = "SETTLE"
    for _ in range(40):
        c.robot.tac = np.array([[0.0, -7.0, 0.0], [0.0, 7.0, 0.0]])
        s(c, 0.02)
    for st in ("PLACE", "PLACE_GUARDED"):
        c.state = st
        for z in [0.0] * 4 + [2.0] * 4:
            c.robot.tac = np.array([[0.0, -7.0, z], [0.0, 7.0, z]])
            s(c, 0.02)
    assert s.steps == 0


def test_slip_step_baseline_offset_alone_gives_no_step():
    # a constant tangential preload from closing (as in step 3) is in the baseline
    s, rec, f = _run_slip([1.5] * 30, settle_t=1.5)
    assert s.steps == 0


def test_slip_step_never_passes_fully_closed():
    s, rec, f = _run_slip([0.0, 0.0, 2.0, 2.0] * 50)   # a jump every reading (50 Hz = 2 ticks)
    assert s.steps > 10
    c = _Ctl()
    c.state = "TRANSPORT"
    assert s._out(c, "TRANSPORT") == 0.0               # fully closed target, not below
    assert s.f_cmd <= KP * 0.04


# --- M2 -----------------------------------------------------------------------------------
def test_admit_desired_force_law_eq_10_to_12():
    a = AdmitGrip({}, KP, k_i=3.0, k_s=3.0, f_min=0.6, f_max=40.0)
    c = _Ctl()
    c.state = "SETTLE"
    fts = [0.0, 0.0, 1.0, 1.0, 3.0, 2.0]
    for ft in fts:
        c.robot.tac = np.array([[0.0, -5.0, ft / 2], [0.0, 5.0, ft / 2]])
        a(c, 0.02)
    # f_n0 = max(0.6, 0.6 + 3 * (1 - 0) + 3 * (3 - 1) + 3 * (2 - 3)) = 0.6 + 3 + 6 - 3 = 6.6
    assert abs(a.f_n0 - 6.6) < 1e-9
    # f_nd = min(40, 6.6 + 3 * 2) = 12.6; the floor: a fall below f_min is held at f_min
    b = AdmitGrip({}, KP, k_i=3.0, k_s=3.0, f_min=0.6)
    c.state = "CLOSE"
    b(c, 0.02)
    c.state = "SETTLE"
    for ft in (2.0, 0.0):
        c.robot.tac = np.array([[0.0, -5.0, ft / 2], [0.0, 5.0, ft / 2]])
        b(c, 0.02)
    assert b.f_n0 == 0.6
    r = AdmitGrip({}, KP, ratchet=True)
    c.state = "SETTLE"
    for ft in (2.0, 0.0):
        c.robot.tac = np.array([[0.0, -5.0, ft / 2], [0.0, 5.0, ft / 2]])
        r(c, 0.02)
    assert r.f_n0 == 0.6                                # ratchet: a fall does not lower it
    fn, ft = pad_forces(np.array([[0.0, -5.0, 1.0], [0.0, 5.0, 1.0]]))
    assert fn == 10.0 and np.allclose(ft, [1.0, 1.0])


def test_admit_eq13_settles_at_the_paper_equilibrium():
    # spring contact, K_e = 1 in force units: f_n = f_ref + u. Constant f_t, so f_nd is constant;
    # paper Eq. 17: steady u* = (f_nd - f_ref) / (K + 1)
    K = 0.5
    a = AdmitGrip({}, KP, k_i=0.0, k_s=3.0, f_min=0.6, K=K)
    c = _Ctl()
    c.state = "SETTLE"
    f_ref, ft = 15.0, 2.0
    fn = f_ref
    for _ in range(3000):
        c.robot.tac = np.array([[0.0, -fn / 2, ft / 2], [0.0, fn / 2, ft / 2]])
        g = a(c, 0.02)
        fn = _force(c, g)
    f_nd = 0.6 + 3.0 * ft
    assert abs(a.u - (f_nd - f_ref) / (K + 1)) < 1e-3
    assert abs(fn - (f_ref + (f_nd - f_ref) / (K + 1))) < 1e-3


def test_admit_closed_loop_holds_the_empty_can_lightly_and_sorts_the_full_one():
    s = SortScene()
    r = run_crush_episode(s, 9000, "admit", CrushTask(20.0), 1.0, 0.003, True)
    e, f = r["cans"]
    assert e["outcome_s3"] == "sorted" and e["ev_f_transport_mean_N"] < 10.0
    assert f["outcome_s3"] == "sorted"


# --- M3 -----------------------------------------------------------------------------------
def _observer_run(load_N: float):
    """Seed 9000, A4 grasp. A known downward force `load_N` is applied exactly at the TCP (as a
    body wrench on the hand, not seen by tau_ext's model) through the fast TO_ABOVE move of the
    full can; the observer runs from its start. Then the can itself is weighed at rest."""
    import mujoco

    from panda_core.estimation.mass import MomentumObserver, tcp_weight_regressor
    from panda_core.eval.sort import STRONG, run_episode
    from panda_core.sim.robot import CONTROL_DT
    s = SortScene()
    d = dict(t0=[], tare=[], free=[], rest=[])

    def load(ctl, r):
        reg = tcp_weight_regressor(ctl.ik, ctl.robot.q())
        return float(reg @ r / (reg @ reg))

    def hook(sc, ctl, i):
        if ctl is None or i != 1:
            return
        rb, state, data = ctl.robot, ctl.state, ctl.robot._s.data
        t = rb.time - ctl._t0
        hand = ctl.ik.hand
        if state == "OBSERVE_SETTLE" and t > 0.25:
            d["t0"].append(rb.external_torque())
        if state == "TO_ABOVE":
            p, _ = ctl.ik.fk(rb.q())                       # TCP, world
            F = np.array([0.0, 0.0, -load_N])
            data.xfrc_applied[hand, :3] = F
            data.xfrc_applied[hand, 3:] = np.cross(p - data.xipos[hand], F)
            if "obs" not in d:
                d["obs"] = MomentumObserver(ctl.ik, 30.0, CONTROL_DT)
                d["obs"].reset(rb.q(), np.mean(d["t0"], 0))
            elif t > 0.3:
                d["free"].append(load(ctl, d["obs"].update(rb.q(), rb.external_torque())))
            else:
                d["obs"].update(rb.q(), rb.external_torque())
        elif state == "TARE" or state == "DESCEND":
            data.xfrc_applied[hand] = 0.0
        if state == "SETTLE" and t > ctl.cfg.settle_s - 0.25:
            d["tare"].append(rb.external_torque())
        if state == "LIFT_SETTLE":
            if "obs2" not in d:
                d["obs2"] = MomentumObserver(ctl.ik, 30.0, CONTROL_DT)
                d["obs2"].reset(rb.q(), np.mean(d["tare"], 0))
            m = load(ctl, d["obs2"].update(rb.q(), rb.external_torque()))
            if t > 0.3:
                reg = tcp_weight_regressor(ctl.ik, rb.q())
                static = float(reg @ (rb.external_torque() - np.mean(d["tare"], 0)) / (reg @ reg))
                d["rest"].append((m, static))
    run_episode(s, 9000, grip=STRONG, frame_hook=hook)
    return d, s.cans[1].mass


def test_momentum_observer_free_arm_known_tcp_load_and_rest():
    d0, _ = _observer_run(0.0)
    assert len(d0["free"]) > 30 and max(abs(x) for x in d0["free"]) < 0.02    # no load seen
    d, mass = _observer_run(3.0)
    m_true = 3.0 / 9.81
    assert max(abs(x - m_true) for x in d["free"]) < 0.1 * m_true, (min(d["free"]), max(d["free"]))
    m, static = np.mean(d["rest"], 0)                   # the held can, arm at rest
    assert abs(m - static) < 0.01 and abs(m - mass) < 0.1 * mass
