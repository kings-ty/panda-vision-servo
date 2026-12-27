"""B1 stage 2 harness: solver settings are applied per trial and always restored."""
import mujoco
import numpy as np

from panda_core.eval import creep
from panda_core.eval.creep import Solver
from panda_core.sim import SimScene


def _opts(s):
    m = s.model
    return (int(m.opt.cone), m.opt.impratio, m.opt.noslip_iterations, m.opt.timestep,
            m.geom_solref[creep.contact_geoms(s)].copy())


def test_contact_geoms_cover_fingers_and_object():
    s = SimScene()
    m = s.model
    bodies = {m.geom_bodyid[g] for g in creep.contact_geoms(s)}
    assert bodies == {m.body("left_finger").id, m.body("right_finger").id, s.object_body}


def test_hold_trial_restores_solver_settings():
    s = SimScene()
    before = _opts(s)
    r = creep.hold_trial(s, 7000, 0.1, 350, Solver("t", cone="elliptic", impratio=2, noslip=3,
                                                     timestep=0.0025, solref_tc=0.01), hold_s=1.5)
    after = _opts(s)
    assert r["reached_hold"]
    assert before[:4] == after[:4] and np.array_equal(before[4], after[4])
    assert not s.data.xfrc_applied.any()


def test_onset_trial_clears_rig_force_and_noslip_elliptic_reaches_mu():
    s = SimScene()
    before = _opts(s)
    r = creep.onset_trial(s, 7000, 0.1, 350, Solver("ell_ns5", cone="elliptic", noslip=5))
    assert r["onset"] and abs(r["ft_over_fn"] - 1.0) < 0.1     # sweep: 0.98-1.00 at this setting
    assert not s.data.xfrc_applied.any()
    assert _opts(s)[:4] == before[:4]


def test_instability_is_reported_not_looped():
    s = SimScene()
    r = creep.hold_trial(s, 7000, 0.1, 350, Solver("ell_imp10", cone="elliptic", impratio=10))
    assert r.get("failed_state") == "UNSTABLE"
