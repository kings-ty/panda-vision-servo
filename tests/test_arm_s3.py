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
