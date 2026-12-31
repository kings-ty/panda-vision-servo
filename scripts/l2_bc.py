"""L2 (docs/DATA_CENTRIC_IMITATION_LEARNING.md): grip-only BC with the Open Images samplers.

    python scripts/l2_bc.py collect --start 11000 --n 20
    python scripts/l2_bc.py replay  DEMO_RUN [--n 5]                  # gates 2-3
    python scripts/l2_bc.py overfit DEMO_RUN [--epochs 150]           # gate 5
    python scripts/l2_bc.py train   DEMO_RUN --sampler F0|F2 --seed 42 [--epochs 10]
    python scripts/l2_bc.py eval    TRAIN_RUN [TRAIN_RUN ...] --epochs 1,2,3,5,10 [--start 11600 --n 100]
    python scripts/l2_bc.py analyse EVAL_RUN                          # re-summarise a saved raw.csv
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panda_core.learning import demo  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

POOL = 7
EVAL_START, EVAL_N = 11600, 100
ROW_KEYS = ("can", "outcome_s3", "crushed", "attempts", "f_pad_max_N", "time_s", "final_state", "t_lift0", "t_trigger")


def _row(seed, c, **kw):
    return dict(seed=seed, **{k: c.get(k) for k in ROW_KEYS}, **kw)


# --- workers (spawn-safe) -------------------------------------------------------------------------
def _collect_task(a):
    seed, out = a
    from panda_core.learning import bc
    e = demo.expert_episode(seed)
    bc.save_episode(Path(out) / f"{seed}.npz", e)
    return [_row(seed, c) for c in e["rows"]]


def _policy_task(a):
    policy_path, seed = a
    from panda_core.learning import bc
    if policy_path is None:
        e = demo.expert_episode(seed, record=False)
        return [_row(seed, c, agent="expert") for c in e["rows"]]
    pol = bc.NumpyPolicy(bc.load_npz(policy_path))
    r = demo.rollout(lambda: (demo.GripAgent(pol, bc.H), None), seed)
    return [_row(seed, c, agent=policy_path) for c in r["rows"]]


def _replay_task(a):
    demo_dir, seed = a
    from panda_core.learning import bc
    cans = bc.load_episode(Path(demo_dir) / f"{seed}.npz")
    ra = demo.ReplayAct(cans)
    r = demo.rollout(lambda: (demo.GripAgent(ra, bc.H), ra.new_can), seed)
    mism = 0
    for tr, c in zip(r["trace"], cans):
        mism += sum(1 for k, o in tr if k >= len(c["obs_pre"]) or not np.array_equal(o, c["obs_pre"][k]))
    return dict(seed=seed, rows=[_row(seed, c) for c in r["rows"]], obs_mismatch=mism, missing=ra.missing,
                n_obs=sum(len(t) for t in r["trace"]))


def _pool(fn, tasks):
    with mp.get_context("spawn").Pool(POOL) as p:
        return p.map(fn, tasks, chunksize=1)


# --- commands ---------------------------------------------------------------------------------------
def collect(a):
    seeds = list(range(a.start, a.start + a.n))
    run = create_run(f"l2_demos_s{a.start}_n{a.n}", dict(expert="early_max_tare", mu=demo.MU, seeds=[seeds[0], seeds[-1]],
                                                         obs="q7 finger1 tau_ext7 tactile3x6, read before each command",
                                                         action="finger target (m) and lift-trigger label"))
    (run / "episodes").mkdir()
    t0 = time.perf_counter()
    rows = [r for rs in _pool(_collect_task, [(s, str(run / "episodes")) for s in seeds]) for r in rs]
    write_rows(run, rows)
    from panda_core.learning import bc
    sp = bc.split_seeds(seeds)
    w = {k: bc.Windows(run / "episodes", v) for k, v in sp.items()}
    tr = w["train"]
    ph, cnt = np.unique(tr.phase, return_counts=True)
    write_metrics(run, dict(
        expert=_summary(rows), split=sp, wall_s=time.perf_counter() - t0,
        windows={k: len(v) for k, v in w.items()}, manifest_sha256={k: v.ids_sha256() for k, v in w.items()},
        train_phase_share={p: float(c / len(tr)) for p, c in sorted(zip(ph, cnt), key=lambda x: -x[1])},
        train_trigger_label_share=float(tr.trig.mean())))
    print(run)


def _summary(rows):
    e = [r for r in rows if r["can"] == "can_empty"]
    f = [r for r in rows if r["can"] == "can_full"]
    n = lambda rs, k: sum(r["outcome_s3"] == k for r in rs)
    return dict(n_empty=len(e), n_full=len(f), empty_sorted=n(e, "sorted"), empty_crushed=n(e, "crushed"),
                empty_floor=n(e, "floor"), full_sorted=n(f, "sorted"), full_floor=n(f, "floor"),
                full_first=sum(r["outcome_s3"] == "sorted" and int(r["attempts"]) == 1 for r in f),
                full_triggered=sum(r["t_trigger"] is not None for r in f),
                empty_triggered=sum(r["t_trigger"] is not None for r in e))


def replay(a):
    demo_dir = Path(a.run) / "episodes"
    seeds = sorted(int(p.stem) for p in demo_dir.glob("*.npz"))[:a.n]
    import csv
    ref = {(int(r["seed"]), r["can"]): r for r in csv.DictReader(open(Path(a.run) / "raw.csv"))}
    res = _pool(_replay_task, [(str(demo_dir), s) for s in seeds])
    diffs = []
    for x in res:
        for r in x["rows"]:
            e = ref[(r["seed"], r["can"])]
            for k in ("outcome_s3", "attempts", "f_pad_max_N", "time_s"):
                if str(r[k]) != e[k]:
                    diffs.append(dict(seed=r["seed"], can=r["can"], field=k, replay=r[k], expert=e[k]))
    run = create_run("l2_gate_replay", dict(demo_run=str(a.run), seeds=seeds))
    write_metrics(run, dict(identical=not diffs and all(x["obs_mismatch"] == 0 for x in res), diffs=diffs,
                            obs_mismatch=sum(x["obs_mismatch"] for x in res), obs_compared=sum(x["n_obs"] for x in res),
                            missing_actions=sum(x["missing"] for x in res)))
    print(run, "identical outcomes:", not diffs, "obs mismatches:", sum(x["obs_mismatch"] for x in res),
          "of", sum(x["n_obs"] for x in res))


def _train(demo_run, strategy, seed, epochs, train_seeds=None, name=None, eval_val=True):
    from panda_core.learning import bc
    import torch
    m = json.load(open(Path(demo_run) / "metrics.json"))
    sp = m["split"] if train_seeds is None else dict(train=train_seeds, val=train_seeds)
    tr = bc.Windows(Path(demo_run) / "episodes", sp["train"])
    va = bc.Windows(Path(demo_run) / "episodes", sp["val"])
    t = bc.Trainer(strategy, tr, va, seed)
    cfg = dict(demo_run=str(demo_run), strategy=strategy, seed=seed, epochs=epochs, H=bc.H, batch=t.batch, lr=1e-3,
               model="MLP 210-256-256-2, ReLU", loss="Huber(grip, normalised) + BCE(trigger)",
               sampler=dict(source="franka_transfer @ 5b82215 (unchanged)", temperature=0.5, exploration=0.2,
                            ema_decay=0.9, max_probability_ratio=20, f2_exponent=1, tags="expert phase one-hot, mask = row"),
               train_seeds=sp["train"], val_seeds=sp["val"], train_windows=len(tr), manifest_sha256=tr.ids_sha256(),
               phase_vocab=t.vocab, torch=str(torch.__version__))
    run = create_run(name or f"l2_train_{strategy}_s{seed}", cfg)
    log = []
    w0 = time.perf_counter()
    for ep in range(epochs):
        st = t.run_epoch()
        st["wall_s"] = time.perf_counter() - w0
        if eval_val:
            st["val"] = t.evaluate(va)
        log.append(st)
        torch.save(t.state(), run / f"ckpt_e{t.epoch}.pt")
        bc.save_npz(run / f"policy_e{t.epoch}.npz", t.export())
        v = st.get("val", {})
        print(f"{strategy} s{seed} epoch {t.epoch} steps {t.steps} loss {st['train_loss']:.4f} "
              f"val {v.get('loss', float('nan')):.4f} ESS {st['ess_frac']:.3f}", flush=True)
    bc.write_json(run / "epochs.json", log)
    write_metrics(run, dict(optimizer_steps=t.steps, epochs=epochs, wall_s=time.perf_counter() - w0,
                            final_val=log[-1].get("val")))
    return run, t


def train(a):
    run, _ = _train(a.run, a.sampler, a.seed, a.epochs)
    print(run)


def overfit(a):
    m = json.load(open(Path(a.run) / "metrics.json"))
    seed = m["split"]["train"][0]
    run, t = _train(a.run, "F0", 42, a.epochs, train_seeds=[seed], name="l2_gate_overfit", eval_val=False)
    v = t.evaluate(t.train_w)
    res = _pool(_policy_task, [(str(run / f"policy_e{a.epochs}.npz"), seed)])
    rows = [r for rs in res for r in rs]
    write_metrics(run, dict(seed=seed, optimizer_steps=t.steps, train_fit=v, rollout=rows))
    print(run, "fit loss", v["loss"], "grip MAE mm", v["grip_mae_mm"], [(r["can"], r["outcome_s3"]) for r in rows])


def evaluate(a):
    seeds = list(range(a.start, a.start + a.n))
    epochs = [int(e) for e in a.epochs.split(",")]
    tasks = [(None, s) for s in seeds]
    for tr in a.runs:
        tasks += [(str(Path(tr) / f"policy_e{e}.npz"), s) for e in epochs for s in seeds]
    t0 = time.perf_counter()
    rows = [r for rs in _pool(_policy_task, tasks) for r in rs]
    run = create_run(f"l2_eval_s{a.start}_n{a.n}", dict(train_runs=[str(r) for r in a.runs], epochs=epochs,
                                                       seeds=[seeds[0], seeds[-1]], mu=demo.MU))
    for r in rows:
        p = r["agent"]
        r["agent"] = "expert" if p == "expert" else Path(p).parent.name + ":" + Path(p).stem.split("_e")[-1]
    write_rows(run, rows)
    _analyse(run, rows, epochs, a.runs, wall_s=time.perf_counter() - t0, n_rollouts=len(tasks))


def _num(rows):
    """raw.csv strings -> python values (so `analyse` and `eval` share one code path)."""
    out = []
    for r in rows:
        r = dict(r)
        for k in ("seed", "attempts"):
            r[k] = int(r[k])
        for k in ("f_pad_max_N", "time_s", "t_lift0", "t_trigger"):
            r[k] = float(r[k]) if r[k] not in ("", None) else None
        r["crushed"] = r["crushed"] in (True, "True")
        out.append(r)
    return out


def _mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans."""
    from math import comb
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    return dict(a_only=n10, b_only=n01, p=p)


def _analyse(run, rows, epochs, train_runs, **extra):
    rows = _num(rows)
    exp = {(r["seed"], r["can"]): r for r in rows if r["agent"] == "expert"}
    out = {"expert": _summary([r for r in rows if r["agent"] == "expert"])}
    for ag in sorted({r["agent"] for r in rows} - {"expert"}, key=lambda x: (x.split(":")[0], int(x.split(":")[1]))):
        rs = [r for r in rows if r["agent"] == ag]
        s = _summary(rs)
        err = []
        for r in rs:
            e = exp[(r["seed"], r["can"])]
            if r["can"] == "can_full" and None not in (r["t_trigger"], r["t_lift0"], e["t_trigger"], e["t_lift0"]):
                err.append((r["t_trigger"] - r["t_lift0"]) - (e["t_trigger"] - e["t_lift0"]))
        s.update(onset_err_s_median=float(np.median(err)) if err else None,
                 onset_abs_err_s_median=float(np.median(np.abs(err))) if err else None,
                 onset_abs_err_s_p90=float(np.percentile(np.abs(err), 90)) if err else None, onset_n=len(err),
                 full_no_first_lift=sum(r["can"] == "can_full" and r["t_lift0"] is None for r in rs),
                 failed_final_state=sum(r["final_state"] != "DONE" for r in rs))
        out[ag] = s
    paired = {}
    names = sorted({r["agent"].split(":")[0] for r in rows} - {"expert"})
    if len(names) == 2:
        key = lambda ag: {(r["seed"]): r["outcome_s3"] == "sorted" for r in rows if r["agent"] == ag and r["can"] == "can_full"}
        for e in epochs:
            a_, b_ = key(f"{names[0]}:{e}"), key(f"{names[1]}:{e}")
            sd = sorted(a_)
            paired[str(e)] = dict(a=names[0], b=names[1], **_mcnemar([a_[k] for k in sd], [b_[k] for k in sd]))
    write_metrics(run, dict(summary=out, paired_full_sorted=paired, **extra))
    for k, v in out.items():
        print(f"{k:32s} full {v['full_sorted']}/{v['n_full']} first {v['full_first']} | empty {v['empty_sorted']} "
              f"crushed {v['empty_crushed']} | floor {v['full_floor'] + v['empty_floor']} | trig full {v['full_triggered']} "
              f"empty {v['empty_triggered']} onset |err| {v.get('onset_abs_err_s_median')} (n {v.get('onset_n')})")
    for e, v in paired.items():
        print("epoch", e, v)
    print(run)


def analyse(a):
    import csv, yaml
    cfg = yaml.safe_load(open(Path(a.run) / "config.yaml"))
    _analyse(Path(a.run), list(csv.DictReader(open(Path(a.run) / "raw.csv"))), cfg["epochs"], cfg["train_runs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "replay", "overfit", "train", "eval", "analyse"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--sampler", default="F0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", default=None)
    a = ap.parse_args()
    a.run = a.runs[0] if a.runs else None
    if a.cmd == "collect":
        a.start, a.n = a.start or 11000, a.n or 20
        collect(a)
    elif a.cmd == "replay":
        a.n = a.n or 5
        replay(a)
    elif a.cmd == "overfit":
        a.epochs = int(a.epochs or 150)
        overfit(a)
    elif a.cmd == "train":
        a.epochs = int(a.epochs or 10)
        train(a)
    elif a.cmd == "analyse":
        analyse(a)
    else:
        a.start, a.n, a.epochs = a.start or EVAL_START, a.n or EVAL_N, a.epochs or "1,2,3,5,10"
        evaluate(a)
