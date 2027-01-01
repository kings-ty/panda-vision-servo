"""L2-F (docs/L2_OBS_PLAN.md) tests 1-5: phase and time-in-phase inputs match between training and
rollout, the sampled batches and the step-0 output are the same for A, B and C, an unseen phase
maps to "other", and the seed sets are disjoint."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco")

from panda_core.learning import bc, grip_diag as gd, obs_ext as X  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DEMO = ROOT / "runs/2026-12-31_l2_demos_s11000_n20"
A_POL = ROOT / "runs/2027-01-01_l2_dagger/models/bc_r0_s42/policy_e10.npz"
SEED = 11001                            # a train episode


@pytest.fixture(scope="module")
def sets():
    sp = json.load(open(DEMO / "metrics.json"))["split"]
    tr = X.attach_features(bc.Windows(DEMO / "episodes", sp["train"]), DEMO / "episodes")
    return tr, bc.Norm.fit(tr)


def _c_policy():
    d = bc.load_npz(A_POL)
    d["W0"] = np.r_[d["W0"], np.zeros((X.EXTRA["C"], d["W0"].shape[1]), np.float32)]
    d.update(cond="C", e_mean=1.0, e_std=2.0)
    return X.ExtPolicy(d)


def test_1_rollout_context_equals_training_features():
    """Expert grip and trigger (the demonstration's trajectory); the policy is queried at every step."""
    _, cans = gd.run(SEED, _c_policy(), handover=None)
    ep = bc.load_episode(DEMO / "episodes" / f"{SEED}.npz")
    seen = set()
    for c, e in zip(cans, ep):
        assert np.array_equal(c["phase"], e["phase"])
        ok = ~np.isnan(e["obs_pre"]).any(1)
        assert (c["ctx_state"][ok] != "").all()
        assert np.allclose(c["obs"][ok], e["obs_pre"][ok], atol=1e-5)          # float32 storage
        assert np.array_equal(c["ctx_state"][ok], e["phase"][ok])
        assert np.allclose(c["ctx_elapsed"][ok], X.elapsed(e["phase"], e["attempt"], e["t"])[ok], atol=1e-6)
        seen |= set(e["phase"][ok].tolist())
    assert seen == set(X.PHASES)


def test_2_sampled_batches_identical_across_conditions(sets):
    tr, norm = sets
    hashes = {}
    for c in X.CONDS:
        t = X.trainer(c, tr, tr, 42, X.ExtNorm.fit(norm, c, tr))
        hashes[c] = [__import__("hashlib").sha256(t.sampler.draw(len(tr)).tobytes()).hexdigest() for _ in range(2)]
    assert hashes["A"] == hashes["B"] == hashes["C"]


def test_3_step0_output_equals_a(sets):
    import torch
    tr, norm = sets
    idx = np.arange(0, len(tr), 97)
    out = {}
    for c in X.CONDS:
        n = X.ExtNorm.fit(norm, c, tr)
        t = X.trainer(c, tr, tr, 42, n)
        with torch.no_grad():
            out[c] = t.model(torch.as_tensor(n.x(tr, idx))).numpy()
        assert t.model.net[0].in_features == 210 + X.EXTRA[c]
    assert np.array_equal(out["A"], out["B"]) and np.array_equal(out["A"], out["C"])


def test_4_unseen_phase_maps_to_other():
    pol = _c_policy()
    f = pol.features(np.zeros((10, 21)), dict(state="RECOVER_REGRASP", elapsed=0.3))
    oh = f[210:210 + X.N_PHASE]
    assert oh[X.OTHER] == 1 and oh.sum() == 1
    assert X.phase_id("LIFT") == X.PHASES.index("LIFT")


def test_5_seed_sets_disjoint():
    import l2_obs
    l2_obs.check_seeds()
