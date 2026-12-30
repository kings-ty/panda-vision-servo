"""L1 (docs/track-c/L1.md): the LLM grip harness. No test calls the API."""
import json
import os

import pytest

from panda_core.eval import crush
from panda_core.eval import llm_policy as lp


def test_parse_force():
    assert lp.parse_force('{"force_N": 12.5, "reason": "gentle"}', 46.0) == (12.5, "gentle")
    assert lp.parse_force('sure: {"force_N": 99, "reason": "x"} done', 46.0)[0] == 46.0     # clipped
    assert lp.parse_force('{"force_N": -3}', 46.0)[0] == 0.0
    for bad in (None, "", "no json", '{"force": 3}', '{"force_N": "abc"}', '{"force_N": NaN}'):
        assert lp.parse_force(bad, 46.0)[0] is None


def test_cost_from_usage():
    u = {"input_tokens": 2000, "input_tokens_details": {"cached_tokens": 1500}, "output_tokens": 300}
    assert lp.cost_usd(u) == pytest.approx((500 * 8 + 1500 * 0.4 + 300 * 40) / 1e6)


def _fake_post(calls):
    def post(body):
        calls.append(body)
        return ({"status": "completed", "model": body["model"], "usage": {"input_tokens": 1000, "output_tokens": 100},
                 "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"force_N": 10, "reason": "r"}'}]}]}, 1.5)
    return post


def test_cache_ledger_and_key_never_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-SECRET")
    calls = []
    c = lp.CachedClient(tmp_path / "cache.jsonl", tmp_path / "ledger.json", live=True, post=_fake_post(calls), cap_usd=1.0)
    a = c.ask("sys", "obs1")
    assert a["cached"] is False and a["latency_s"] == 1.5 and len(calls) == 1
    assert c.ask("sys", "obs1")["cached"] is True and len(calls) == 1         # second time: from the cache
    # a fresh client reads the cache from disk; cache-only mode never posts
    c2 = lp.CachedClient(tmp_path / "cache.jsonl", tmp_path / "ledger.json", live=False, post=_fake_post(calls))
    assert c2.ask("sys", "obs1")["text"] == a["text"]
    with pytest.raises(lp.CacheMiss):
        c2.ask("sys", "obs2")
    assert len(calls) == 1
    assert lp.Ledger(tmp_path / "ledger.json").total == pytest.approx(lp.cost_usd({"input_tokens": 1000, "output_tokens": 100}))
    for f in tmp_path.iterdir():
        assert "SECRET" not in f.read_text()


def test_budget_cap_stops_before_calling(tmp_path):
    (tmp_path / "ledger.json").write_text(json.dumps({"total_usd": 5.0, "calls": 9}))
    calls = []
    c = lp.CachedClient(tmp_path / "cache.jsonl", tmp_path / "ledger.json", live=True, post=_fake_post(calls), cap_usd=5.0)
    with pytest.raises(lp.BudgetStop):
        c.ask("sys", "obs")
    assert calls == []


def _episode(policy, latency, seed=9000, mu=1.0, obs="full", moving=False):
    import scripts_l1 as s
    crush.LLM_ATTACH = s.make_attach(lp.FakeClient(policy, latency), obs, moving)
    try:
        return s.episode(seed, mu, "llm")
    finally:
        crush.LLM_ATTACH = None


@pytest.fixture(autouse=True)
def _script_module(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    monkeypatch.syspath_prepend(str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("scripts_l1", root / "scripts" / "l1_astra.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scripts_l1"] = mod
    spec.loader.exec_module(mod)
    yield


def test_closed_loop_with_fake_llm_and_latency_hold():
    import scripts_l1 as s
    rows = _episode(s.fake_policy, 1.0)
    assert [r["outcome_s3"] for r in rows] == ["sorted", "sorted"]
    e = [r for r in rows if r["can"] == "can_empty"][0]
    assert not e["crushed"] and e["llm_calls"] == 1 and e["llm_invalid"] == 0      # D2 only
    o = e["llm_decisions"][0]["obs"]
    assert o["load_kg"] is not None and abs(o["load_kg"]) < 0.1 and o["current_force_N"] == 15.0
    f = [r for r in rows if r["can"] == "can_full"][0]
    assert f["llm_decisions"][0]["obs"]["load_kg"] > 0.18 and f["f_transport"] == 46.0


def test_tactile_condition_hides_the_load():
    import scripts_l1 as s
    rows = _episode(s.fake_policy, 0.5, obs="tactile")
    for r in rows:
        o = r["llm_decisions"][0]["obs"]
        assert "load_kg" not in o and o["pads_N"] is not None
    sp = lp.system_prompt(20, 46, 15, 0.1, 0.1, "tactile")
    assert "load_kg" not in sp and "load_kg" in lp.system_prompt(20, 46, 15, 0.1, 0.1, "full")


def test_moving_counterfactual_does_not_pause():
    import scripts_l1 as s
    pause = _episode(s.fake_policy, 3.0)
    move = _episode(s.fake_policy, 3.0, moving=True)
    for a, b in zip(pause, move):
        assert b["time_s"] < a["time_s"] - 2.5            # the 3 s hold is gone
    # the first can's question is the same; later cans see shifted sensor noise, hence ActionReplay
    assert pause[0]["llm_decisions"][0]["obs"] == move[0]["llm_decisions"][0]["obs"]


def test_invalid_answers_keep_the_force_and_are_counted():
    rows = _episode(lambda o: "I would squeeze gently.", 0.5)
    assert all(r["llm_invalid"] == r["llm_calls"] > 0 for r in rows)


def test_latency_costs_simulated_time():
    import scripts_l1 as s
    fast = _episode(s.fake_policy, 0.0)
    slow = _episode(s.fake_policy, 3.0)
    for a, b in zip(fast, slow):
        assert b["time_s"] - a["time_s"] == pytest.approx(3.0, abs=0.05)     # one decision, 3 s held


def test_replay_is_deterministic():
    import scripts_l1 as s
    a = _episode(s.fake_policy, 1.0)
    b = _episode(s.fake_policy, 1.0)
    key = lambda r: (r["can"], r["outcome_s3"], r["attempts"], r["f_pad_max_N"], r["time_s"])
    assert [key(r) for r in a] == [key(r) for r in b]
