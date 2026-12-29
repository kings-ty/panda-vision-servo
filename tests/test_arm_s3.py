"""ARM-style step 3 (docs/arm/S3.md): the crush rule and the gentle-grip empty check."""
from panda_core.eval.crush import CrushTask, run_crush_episode
from panda_core.sim.sort_scene import SortScene


def test_fixed_max_crushes_the_empty_can_and_sorts_the_full_one():
    s = SortScene()
    r = run_crush_episode(s, 9000, "fixed_max", CrushTask(20.0), 1.0)
    e, f = r["cans"]
    assert e["crushed"] and e["outcome_s3"] == "crushed" and e["f_pad_max_N"] > 20
    assert not f["crushed"] and f["outcome_s3"] == "sorted"


def test_gentle_grip_holds_the_empty_can_below_the_limit():
    s = SortScene()
    r = run_crush_episode(s, 9000, "fixed_gentle", CrushTask(20.0), 1.0)
    e = r["cans"][0]
    assert e["outcome_s3"] == "sorted" and e["f_pad_max_N"] < 20


# --- round 2 (S3.md) -------------------------------------------------------------------------
import numpy as np  # noqa: E402

from panda_core.eval.sort import closing_axis_clearance  # noqa: E402


def test_closing_axis_clearance_sees_a_neighbour_on_the_axis_only():
    c = np.zeros(2)
    nb = [(np.array([0.0, 0.097]), 0.033)]          # neighbour 97 mm away along y
    assert closing_axis_clearance(c, np.array([0.0, 1.0]), nb) < 0       # finger hits it
    assert closing_axis_clearance(c, np.array([1.0, 0.0]), nb) > 0.01    # across: clear
    assert closing_axis_clearance(c, np.array([1.0, 0.0]), []) == np.inf


def test_torque_trigger_closes_on_the_full_can_and_not_on_the_empty_one():
    # seed 9000, mu 1.0, neighbour-aware axis: the full can's lift load passes M_TRIGGER, the
    # empty can's does not; nothing drops, so the slip log stays near zero
    s = SortScene()
    r = run_crush_episode(s, 9000, "early_max", CrushTask(20.0), 1.0, avoid_neighbours=True)
    e, f = r["cans"]
    assert not e.get("triggered") and not e["crushed"] and e["outcome_s3"] == "sorted"
    assert f.get("triggered") and f["outcome_s3"] == "sorted"
    assert e["ev_slip_max_mm"] < 5 and f["ev_slip_max_mm"] < 5 and f["ev_lost_state"] == ""


def test_slip_log_records_a_lost_can_with_a_positive_slide():
    # mu 0.2 at the gentle grip: the full can is not carried; the slide is positive and large
    s = SortScene()
    s.set_can_friction(0.2)
    try:
        r = run_crush_episode(s, 9000, "fixed_gentle", CrushTask(20.0), 0.2)
    finally:
        s.set_can_friction(1.0)
    f = r["cans"][1]
    assert f["outcome_s3"] != "sorted" and f["ev_slip_max_mm"] > 30 and f["ev_lost_state"].startswith("LIFT")


def test_tactile3_upward_pad_force_carries_the_held_can():
    # A4 palm clearance (no palm contact), hand still in the lift hold: the pads' upward force on
    # the can is its weight (hand z points down, so the sum's z is minus the weight)
    from panda_core.eval.sort import STRONG, run_episode
    s = SortScene()
    seen = {}

    def hook(sc, ctl, i):
        if ctl is not None and ctl.state == "LIFT_SETTLE" and ctl.robot.time - ctl._t0 > 0.3:
            seen.setdefault(i, -float(ctl.robot.tactile3().sum(0)[2]))
    run_episode(s, 9000, grip=STRONG, frame_hook=hook)
    for i, c in enumerate(s.cans):
        assert abs(seen[i] - 9.81 * c.mass) < 0.3, (c.name, seen[i])
