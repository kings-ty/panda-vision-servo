"""L2-D wiring (docs/L2_DIAGNOSIS.md): each condition replaces only what it says it replaces."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
from panda_core.eval import crush  # noqa: E402
from panda_core.learning import bc, demo, diag  # noqa: E402
from panda_core.sim.sort_scene import SortScene  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POL = ROOT / "runs/2026-12-31_l2_train_F0_s42/policy_e10.npz"
K = ("outcome_s3", "attempts", "f_pad_max_N", "time_s")
SEED = 11600


def _key(rows):
    return [tuple(r[k] for k in K) for r in rows]


def test_r0_is_the_recorded_expert():
    e = demo.expert_episode(SEED)
    rows, cans = diag.run("R0", SEED)
    assert _key(rows) == _key(e["rows"])
    for c, ec in zip(cans, e["cans"]):
        assert len(c["obs"]) == len(ec["obs_pre"])
        assert np.allclose(c["obs"][1:], ec["obs_pre"][1:], atol=1e-5, equal_nan=True)
        assert (c["phase"] == ec["phase"]).all() and np.allclose(c["cmd"], ec["grip"])


@pytest.mark.skipif(not POL.exists(), reason="pilot checkpoint not present")
def test_r3_is_the_pilot_grip_agent():
    pol = bc.NumpyPolicy(bc.load_npz(POL))
    ref = demo.rollout(lambda: (demo.GripAgent(pol, bc.H), None), SEED)
    rows, cans = diag.run("R3", SEED, pol)
    assert _key(rows) == _key(ref["rows"])
    for c, tr in zip(cans, ref["trace"]):
        for k, o in tr:
            assert np.allclose(c["obs"][k], o, atol=1e-5)


def test_base_hook_equals_the_builtin_strategy_under_the_same_reading_schedule():
    # R4 = fixed_gentle through the base hook, reading the observation every step. Reading draws the
    # sequential sensor noise, so the reference reads on the same schedule (the demo recorder).
    rows, _ = diag.run("R4", SEED)
    sc = SortScene()
    sc.set_can_friction(demo.MU)
    ref = crush.run_crush_episode(sc, SEED, "fixed_gentle", crush.CrushTask(crush.F_CRUSH_CRITERION), demo.MU,
                                  crush.EVAL_CLEARANCE, crush.EVAL_AVOID, frame_hook=demo.Recorder())
    assert _key(rows) == _key(ref["cans"])


@pytest.mark.skipif(not POL.exists(), reason="pilot checkpoint not present")
def test_batched_forward_equals_numpy_policy():
    pol = bc.NumpyPolicy(bc.load_npz(POL))
    X = np.random.default_rng(0).normal(0, 1, (5, bc.H, diag.FEAT)).astype(np.float32) * pol.norm.std + pol.norm.mean
    g, p = diag.forward(pol, X)
    for i in range(5):
        g1, p1 = pol(X[i])
        assert abs(g[i] - g1) < 1e-6 and abs(p[i] - p1) < 1e-6


def test_windows_clip_to_first_reading():
    obs = np.full((6, diag.FEAT), np.nan, np.float32)
    obs[2:] = np.arange(4)[:, None]
    ks, X = diag.windows(obs, H=3)
    assert ks.tolist() == [2, 3, 4, 5]
    assert X[0, :, 0].tolist() == [0, 0, 0] and X[3, :, 0].tolist() == [1, 2, 3]
