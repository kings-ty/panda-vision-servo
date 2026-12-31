"""L2 (docs/DATA_CENTRIC_IMITATION_LEARNING.md): the reused samplers, split isolation, windows,
checkpoint resume, and the recorder/replay contract. CPU only; skipped without torch."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from panda_core.learning import bc, demo  # noqa: E402
from panda_core.learning import oi  # noqa: E402
from panda_core.learning.oi import adapter, samplers  # noqa: E402


def test_reused_sampler_files_unchanged():
    d = Path(oi.__file__).parent
    for f, h in oi.SHA256.items():
        assert hashlib.sha256((d / f).read_bytes()).hexdigest() == h


def _tags(phases):
    vocab = sorted(set(phases))
    t = np.zeros((len(phases), len(vocab)), np.int8)
    t[np.arange(len(phases)), [vocab.index(p) for p in phases]] = 1
    return vocab, t


def test_f2_is_inverse_frequency_exponent_one_then_mixed_and_capped():
    phases = ["A"] * 90 + ["B"] * 9 + ["C"] * 1
    _, t = _tags(phases)
    s = adapter.build("F2", [str(i) for i in range(100)], t, t.copy(), 0)
    n, K = 100, 3
    raw = np.array([1 / (K * {"A": 90, "B": 9, "C": 1}[p]) for p in phases])
    want = samplers.capped_distribution(raw / raw.sum(), 0.2, 20)
    assert np.allclose(s.prob, want)
    # mass per phase before mixing is 1/K each; the cap 20/N binds on the single C window
    assert s.prob.max() <= 20 / n + 1e-12
    assert np.isclose(s.prob[phases.index("C")], 20 / n)


def test_f0_uniform_and_draws_with_replacement():
    _, t = _tags(["A"] * 50 + ["B"] * 50)
    s = adapter.build("F0", [str(i) for i in range(100)], t, t.copy(), 1)
    assert np.allclose(s.prob, 0.01)
    idx = s.draw(100)
    assert len(idx) == 100 and len(np.unique(idx)) < 100       # with replacement


def test_f1_warmup_uniform_then_squared_ema():
    _, t = _tags(["A"] * 10)
    s = adapter.build("F1", [str(i) for i in range(10)], t, t.copy(), 0)
    assert np.allclose(s.prob, 0.1)                             # warm-up epoch
    idx = np.arange(10)
    loss = torch.arange(1, 11, dtype=torch.float32)
    adapter.record(s, idx, loss, torch.ones(10, dtype=torch.bool))
    adapter.finish_epoch(s)
    raw = np.arange(1, 11, dtype=float) ** 2                    # EMA ** (1 / 0.5)
    assert np.allclose(s.prob, samplers.capped_distribution(raw / raw.sum(), 0.2, 20))


def test_split_by_episode_is_disjoint_and_fixed():
    sp = bc.split_seeds(range(11000, 11020))
    a, b, c = map(set, (sp["train"], sp["val"], sp["test"]))
    assert not (a & b or a & c or b & c) and len(a | b | c) == 20
    assert sp == bc.split_seeds(list(range(11019, 10999, -1)))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    for s in (11000, 11001):
        bc.save_episode(d / f"{s}.npz", demo.expert_episode(s))
    return d


def test_windows_stay_inside_their_can_and_skip_the_unread_first_step(tiny):
    w = bc.Windows(tiny, [11000])
    ids = [tuple(map(int, i.split(":"))) for i in w.ids]
    assert ids[0] == (11000, 0, 1)                              # step 0 of the first can has no observation
    can_of_row = np.concatenate([[i] * len(c["grip"]) for i, c in enumerate(bc.load_episode(tiny / "11000.npz"))])
    for j in range(0, len(w), 97):
        rows = w.hist[j]
        assert (np.diff(rows) >= 0).all() and len(set(can_of_row[rows])) == 1


def test_checkpoint_resume_gives_identical_next_draws_and_weights(tiny):
    tr = bc.Windows(tiny, [11000])
    a = bc.Trainer("F2", tr, tr, 42)
    a.run_epoch()
    st = a.state()
    a.run_epoch()
    b = bc.Trainer("F2", tr, tr, 42)
    b.load(st)
    b.run_epoch()
    assert b.steps == a.steps
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(p, q)
    assert np.array_equal(a.sampler.draw(50), b.sampler.draw(50))


def test_same_seed_same_initial_weights_across_samplers(tiny):
    tr = bc.Windows(tiny, [11000])
    a, b = bc.Trainer("F0", tr, tr, 7), bc.Trainer("F2", tr, tr, 7)
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(p, q)


def test_numpy_policy_matches_torch(tiny):
    tr = bc.Windows(tiny, [11000])
    t = bc.Trainer("F0", tr, tr, 3)
    pol = bc.NumpyPolicy(t.export())
    j = np.arange(5)
    with torch.no_grad():
        y = t.model(torch.as_tensor(t.norm.x(tr, j))).numpy()
    for k in j:
        g, p = pol(tr.obs[tr.hist[k]])
        assert np.isclose(g, np.clip(y[k, 0] * t.norm.g_std + t.norm.g_mean, 0, 0.04), atol=1e-6)
        assert np.isclose(p, 1 / (1 + np.exp(-y[k, 1])), atol=1e-6)


def test_replay_of_recorded_actions_reproduces_the_expert(tiny):
    cans = bc.load_episode(tiny / "11001.npz")
    ra = demo.ReplayAct(cans)
    r = demo.rollout(lambda: (demo.GripAgent(ra, bc.H), ra.new_can), 11001)
    e = demo.expert_episode(11001, record=False)
    for x, y in zip(r["rows"], e["rows"]):
        assert (x["outcome_s3"], x["attempts"], x["f_pad_max_N"]) == (y["outcome_s3"], y["attempts"], y["f_pad_max_N"])
    for tr, c in zip(r["trace"], cans):
        assert all(np.array_equal(o, c["obs_pre"][k]) for k, o in tr)
