"""L2-G (docs/L2_DART_PLAN.md) tests 1-5: DART labels are the expert plan while the executed command
carries the noise, the episodes load as demonstrations, sigma = 0 reproduces the clean demonstration,
the noise is reproducible, and every model gets the same updates and initial weights."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco")

from panda_core.learning import bc, dagger, dart, grip_diag as gd, obs_ext  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "runs/2026-12-31_l2_demos_s11000_n20"
SEED = 11001


@pytest.fixture(scope="module")
def noisy():
    return dart.collect(SEED, 0.002)


def test_1_command_is_plan_plus_scheduled_offset():
    noise = dart.Noise(SEED, 0.002)
    _, cans = gd.run(SEED, None, handover=None, trig="expert", delta=noise)
    plan = np.concatenate([c["plan"] for c in cans])
    cmd = np.concatenate([c["cmd"] for c in cans])
    m = ~np.isnan(plan)
    offs = np.array([d for _, d in noise.log])
    assert len(offs) == m.sum()                                   # one offset per commanded step
    assert np.allclose(cmd[m], np.clip(plan[m] + offs, 0.0, 0.04), atol=1e-9)
    assert (np.abs(cmd[m] - plan[m]) > 5e-4).any()
    assert all(d == noise.offset(t) for t, d in noise.log)


def test_1b_collected_label_equals_plan(noisy):
    rows, ep, info, noise = noisy
    _, cans = gd.run(SEED, None, handover=None, trig="expert", delta=dart.Noise(SEED, 0.002))
    for c, e in zip(cans, ep["cans"]):
        ok = ~np.isnan(e["obs_pre"]).any(1)
        assert np.allclose(e["grip"][ok], c["plan"][ok])
        assert not np.allclose(c["cmd"][ok], e["grip"][ok], atol=5e-4)   # the command is not the label


def test_2_format_loads_as_demonstrations(noisy, tmp_path):
    bc.save_episode(tmp_path / f"{SEED}.npz", noisy[1])
    w = obs_ext.attach_features(bc.Windows(tmp_path, [SEED]), tmp_path)
    assert len(w) == dagger.window_count(noisy[1]) and len(w.pid) == len(w)


def test_3_zero_noise_is_the_expert():
    _, ep, info, _ = dart.collect(SEED, 0.0)
    for c, e in zip(ep["cans"], bc.load_episode(DEMO / "episodes" / f"{SEED}.npz")):
        ok = ~np.isnan(e["obs_pre"]).any(1)
        assert np.array_equal(ok, ~np.isnan(c["obs_pre"]).any(1))
        assert np.allclose(c["obs_pre"][ok], e["obs_pre"][ok], atol=1e-5)
        assert np.allclose(c["grip"][ok], e["grip"][ok], atol=1e-8)
        assert np.array_equal(c["trig"], e["trig"]) and np.array_equal(c["phase"], e["phase"])


def test_4_noise_reproducible():
    a, b, c = dart.Noise(SEED, 0.002), dart.Noise(SEED, 0.002), dart.Noise(SEED + 1, 0.002)
    assert np.array_equal(a.table, b.table) and not np.array_equal(a.table, c.table)
    assert abs(a.table.std() - 0.002) < 2e-4


def test_5_fixed_draws_and_initial_weights():
    sp = json.load(open(DEMO / "metrics.json"))["split"]
    tr = obs_ext.attach_features(bc.Windows(DEMO / "episodes", sp["train"][:2]), DEMO / "episodes")
    norm = bc.Norm.fit(tr)
    for cond in ("A", "C"):
        t = obs_ext.trainer(cond, tr, tr, 42, obs_ext.ExtNorm.fit(norm, cond, tr))
        sd = t.model.state_dict()
        w0 = sd["net.0.weight"].numpy()[:, :210]
        t0 = obs_ext.trainer("A", tr, tr, 42, obs_ext.ExtNorm.fit(norm, "A", tr))
        assert np.array_equal(w0, t0.model.state_dict()["net.0.weight"].numpy())
        t.draw_n = 57735
        st = t.run_epoch()
        assert st["optimizer_steps"] == 226
