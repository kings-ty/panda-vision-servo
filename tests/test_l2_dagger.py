"""L2-E (docs/L2_DAGGER_PLAN.md section 6): the tests written before the run."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from panda_core.learning import bc, dagger, diag, grip_diag as gd  # noqa: E402

DEMO = ROOT / "runs/2026-12-31_l2_demos_s11000_n20"
F0 = ROOT / "runs/2026-12-31_l2_train_F0_s42"


def _pol(e):
    return bc.NumpyPolicy(bc.load_npz(F0 / f"policy_e{e}.npz"))


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    d = tmp_path_factory.mktemp("dag")
    pol = _pol(2)
    rows, ep, info = dagger.collect(12100, pol)
    bc.save_episode(d / "12100.npz", ep)
    return d, pol, rows, ep, info


def test_labels_are_expert_queries_and_windows_match_the_policy_input(collected):
    d, pol, rows, ep, info = collected
    # the same rollout again (deterministic), with the policy's live outputs
    _, cans = gd.run(12100, pol, handover="start", trig="expert")
    w = bc.Windows(d, [12100])
    assert len(w) == sum(i["labelled"] for i in info) > 0
    can, k = np.array([int(x.split(":")[1]) for x in w.ids]), np.array([int(x.split(":")[2]) for x in w.ids])
    for i, c in enumerate(cans):
        m = can == i
        np.testing.assert_array_equal(w.grip[m], c["plan"][k[m]].astype(w.grip.dtype))       # label = g_planned
        X = w.obs[w.hist[m]]                                                                   # the stored window
        g, _ = diag.forward(pol, X)
        np.testing.assert_allclose(g, c["act"][k[m], 0], atol=1e-6)                            # = what the policy saw
        assert c["bc_on"][k[m]].all()


def test_truncation_cuts_at_the_first_failure(collected):
    d, pol, rows, ep, info = collected
    for c, i in zip(ep["cans"], info):
        valid = ~np.isnan(c["obs_pre"][:, 0])
        assert not valid[i["cut"]:].any()
        assert i["cut_reason"] in ("none", "crush", "retry", "floor")
    # seed 12100 with F0 e2: the empty can is crushed (L2-D2's failure mode), so it must be cut
    emp = next(x for x in info if x["can"] == "can_empty")
    assert emp["cut_reason"] == "crush" and emp["cut"] < emp["n"]


def test_equal_labels_and_updates_for_both_arms():
    sp = bc.split_seeds(range(11000, 11020))
    tr = bc.Windows(DEMO / "episodes", sp["train"][:2])
    va = bc.Windows(DEMO / "episodes", sp["val"][:1])
    extra = bc.Windows(DEMO / "episodes", sp["train"][2:4])
    pool = bc.Windows(DEMO / "episodes", sp["train"][4:7])
    norm = bc.Norm.fit(tr)
    a = dagger.Pooled([(tr, None), (extra, None)])
    b = dagger.Pooled([(tr, None), (pool, dagger.demo_subset(pool, len(extra), 42))])
    assert len(a) == len(b)
    ta, tb = dagger.trainer(a, va, 42, norm), dagger.trainer(b, va, 42, norm)
    ta.run_epoch(); tb.run_epoch()
    assert ta.steps == tb.steps
    assert ta.norm is norm and tb.norm is norm
    np.testing.assert_array_equal(ta.export()["mean"], norm.mean)
    assert dagger.init_hash(42) == dagger.init_hash(42) != dagger.init_hash(123)
    # nested subsets across rounds
    s1, s2 = dagger.demo_subset(pool, 100, 42), dagger.demo_subset(pool, 200, 42)
    assert set(s1) <= set(s2)


def test_seed_sets_are_disjoint():
    import l2_dagger
    s = l2_dagger.check_seeds()
    assert s["dev"] == [11600, 11699] and s["final"] == [11800, 11899]


def test_round0_reproduces_the_l2_checkpoint():
    sp = bc.split_seeds(range(11000, 11020))
    tr, va = bc.Windows(DEMO / "episodes", sp["train"]), bc.Windows(DEMO / "episodes", sp["val"])
    t = dagger.trainer(tr, va, 42, bc.Norm.fit(tr))
    for _ in range(10):
        t.run_epoch()
    assert t.steps == 2260
    ref = bc.load_npz(F0 / "policy_e10.npz")
    got = t.export()
    for k in ref:
        np.testing.assert_allclose(np.asarray(got[k]), ref[k], atol=1e-6, err_msg=k)
