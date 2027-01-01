"""L2-E (docs/L2_DAGGER_PLAN.md): DAgger vs extra expert demonstrations for the grip head.

    python scripts/l2_dagger.py run                 # dev: round 0-3, both arms, 3 training seeds, seeds 11600-11699
    python scripts/l2_dagger.py final RUN           # final seeds 11800-11899, round 3, epoch 10 (run once)
    python scripts/l2_dagger.py analyse RUN         # re-summarise the saved rows

Arms: BC (round 0, base data only), BC+demo (base + expert-demo windows, subsampled to DAgger's count)
and DAgger (base + labelled rollouts of the previous round's policy: BC grip, expert trigger, expert
labels). Same initial weights, frozen normalisation, F0 sampler and 10 epochs at every data size.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

DEMO = ROOT / "runs/2026-12-31_l2_demos_s11000_n20"
R0_TRACES = ROOT / "runs/2027-01-01_l2_grip_s11600_n100/r0_traces"
TRAIN_SEEDS = (42, 123, 2026)
ROUNDS = 3
EPISODES_PER_ROUND = 14
EPOCHS = 10
CKPTS = (3, 5, 10)                      # 30 / 50 / 100 % of S_r (epoch granularity; the plan said 25 / 50 / 100 %)
COLLECT_POLICY_EPOCH = 10
DEV = (11600, 100)
FINAL = (11800, 100)
DEMO_POOL = (13000, 60)                 # expert episodes for BC+demo; subsampled per round and training seed
MODES = ("R3x", "R1")                   # R3x: BC grip + BC trigger (primary); R1: BC grip + expert trigger
POOL = 7
LOG = None


def collect_seeds(r):
    return list(range(12000 + 100 * r, 12000 + 100 * r + EPISODES_PER_ROUND))


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def check_seeds():
    base = set(range(11000, 11020))
    dev, fin = set(range(DEV[0], DEV[0] + DEV[1])), set(range(FINAL[0], FINAL[0] + FINAL[1]))
    col = {s for r in range(1, ROUNDS + 1) for s in collect_seeds(r)}
    dem = set(range(DEMO_POOL[0], DEMO_POOL[0] + DEMO_POOL[1]))
    sets = dict(base=base, dev=dev, final=fin, collect=col, demo=dem)
    for a in sets:
        for b in sets:
            if a < b:
                assert not (sets[a] & sets[b]), f"seed overlap {a}/{b}"
    return {k: [min(v), max(v)] for k, v in sets.items()}


# --- workers (spawn-safe) -------------------------------------------------------------------------------
GRP = None


def _grp(phases):
    global GRP
    if GRP is None:
        from l2_grip import GRP as G
        GRP = G
    return np.array([GRP.get(str(p), "other") for p in phases])


def _pol(path):
    from panda_core.learning import bc
    return bc.NumpyPolicy(bc.load_npz(path))


def _task(a):
    kind = a["kind"]
    t0 = time.perf_counter()
    if kind == "expert":
        from panda_core.learning import bc, demo
        e = demo.expert_episode(a["seed"])
        bc.save_episode(Path(a["out"]), e)
        return dict(a, rows=[dict(can=c["can"], outcome=c["outcome_s3"]) for c in e["rows"]], wall=time.perf_counter() - t0)
    if kind == "collect":
        from panda_core.learning import bc, dagger
        rows, ep, info = dagger.collect(a["seed"], _pol(a["policy"]))
        bc.save_episode(Path(a["out"]), ep)
        return dict(a, rows=[dict(can=r["can"], outcome=r["outcome_s3"]) for r in rows], info=info, wall=time.perf_counter() - t0)
    # eval
    from panda_core.learning import grip_diag as gd
    rows, cans = gd.run(a["seed"], _pol(a["policy"]), handover="start", trig="bc" if a["mode"] == "R3x" else "expert")
    err = {}
    for c in cans:
        m = c["bc_on"] & ~np.isnan(c["plan"])
        e = (c["cmd"][m] - c["plan"][m]) * 1e3
        for G, x in zip(_grp(c["phase"][m]), e):
            s = err.setdefault((G, c["name"]), [0, 0.0, 0.0])
            s[0] += 1; s[1] += abs(x); s[2] += x
    out = [dict(can=r["can"], outcome=r["outcome_s3"], attempts=r["attempts"], f_pad_max_N=r["f_pad_max_N"]) for r in rows]
    return dict(a, rows=out, err={f"{g}|{c}": v for (g, c), v in err.items()}, wall=time.perf_counter() - t0)


def run_pool(tasks, beat_s=30, stall_s=600):
    t0 = last_done = last_beat = time.time()
    done = 0
    out = []
    with mp.get_context("spawn").Pool(POOL) as p:
        it = p.imap_unordered(_task, tasks, chunksize=1)
        while done < len(tasks):
            try:
                r = it.next(timeout=beat_s)
            except mp.TimeoutError:
                idle = time.time() - last_done
                log(f"heartbeat: {done}/{len(tasks)} done, {idle:.0f} s since the last result")
                if idle > stall_s:
                    log(f"STALL: no result for {idle:.0f} s; terminating the pool")
                    p.terminate()
                    raise RuntimeError("pool stalled")
                continue
            done += 1
            last_done = time.time()
            out.append(r)
            if time.time() - last_beat >= beat_s or done == len(tasks):
                el = time.time() - t0
                log(f"progress: {done}/{len(tasks)} ({r['kind']} {r.get('model', '')} {r['seed']}, {r['wall']:.1f} s), "
                    f"elapsed {el:.0f} s, eta {el / done * (len(tasks) - done):.0f} s")
                last_beat = time.time()
    return out


# --- training -------------------------------------------------------------------------------------------
def base_sets():
    from panda_core.learning import bc
    sp = json.load(open(DEMO / "metrics.json"))["split"]
    assert sp == bc.split_seeds(range(11000, 11020)), "split differs from the L2 demonstrations"
    tr = bc.Windows(DEMO / "episodes", sp["train"])
    va = bc.Windows(DEMO / "episodes", sp["val"])
    return tr, va, bc.Norm.fit(tr), sp


def train_model(run, name, train, val, seed, norm):
    """10 epochs of the pooled data (S_r = 10 * N_r draws), checkpoints CKPTS; returns metadata."""
    import torch
    from panda_core.learning import bc, dagger
    out = run / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    t = dagger.trainer(train, val, seed, norm)
    log_ = []
    for _ in range(EPOCHS):
        st = t.run_epoch()
        st["val"] = t.evaluate(val)
        log_.append(dict(epoch=st["epoch"], steps=st["optimizer_steps"], train_loss=st["train_loss"],
                         val_loss=st["val"]["loss"], val_grip_mae_mm=st["val"]["grip_mae_mm"], val_trig_acc=st["val"]["trig_acc"]))
        if t.epoch in CKPTS:
            bc.save_npz(out / f"policy_e{t.epoch}.npz", t.export())
    meta = dict(model=name, seed=seed, windows=len(train), steps=t.steps, init_sha256=dagger.init_hash(seed),
                norm_sha256=_norm_hash(norm), manifest_sha256=train.ids_sha256(), torch=str(torch.__version__),
                epochs=log_)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    return meta


def _norm_hash(norm):
    import hashlib
    h = hashlib.sha256()
    for v in (norm.mean, norm.std, np.float32(norm.g_mean), np.float32(norm.g_std)):
        h.update(np.asarray(v, np.float32).tobytes())
    return h.hexdigest()


def eval_tasks(run, models, seeds, modes=MODES, ckpts=CKPTS):
    t = []
    for name in models:
        for e in ckpts:
            for mode in modes:
                for s in seeds:
                    t.append(dict(kind="eval", model=name, epoch=e, mode=mode, seed=s,
                                  policy=str(run / "models" / name / f"policy_e{e}.npz")))
    return t


def model_name(arm, r, seed):
    return "bc_r0_s%d" % seed if r == 0 else f"{arm}_r{r}_s{seed}"


# --- analysis -------------------------------------------------------------------------------------------
def flatten(evals):
    rows = []
    for x in evals:
        for c in x["rows"]:
            rows.append(dict(model=x["model"], epoch=x["epoch"], mode=x["mode"], seed=x["seed"], **c))
    return rows


def parse_model(name):
    p = name.split("_")
    return dict(arm=p[0], round=int(p[1][1:]), train_seed=int(p[2][1:]))


def summarise(run, evals, tag):
    from l2_diag import mcnemar
    rows = flatten(evals)
    write_rows(run, rows, f"eval_{tag}.csv")
    ep = {}
    for r in rows:
        k = (r["model"], r["epoch"], r["mode"])
        ep.setdefault(k, {}).setdefault(r["seed"], {})[r["can"]] = r
    summ = []
    for (model, e, mode), by in sorted(ep.items()):
        seeds = sorted(by)
        emp = [by[s]["can_empty"] for s in seeds]
        ful = [by[s]["can_full"] for s in seeds]
        both = [by[s]["can_empty"]["outcome"] == "sorted" and by[s]["can_full"]["outcome"] == "sorted" for s in seeds]
        f = lambda L, o: float(np.mean([c["outcome"] == o for c in L]))
        summ.append(dict(**parse_model(model), model=model, epoch=e, mode=mode, n=len(seeds), both_success=float(np.mean(both)),
                         empty_sorted=f(emp, "sorted"), empty_crushed=f(emp, "crushed"), empty_not_moved=f(emp, "not_moved"),
                         full_sorted=f(ful, "sorted"), full_floor=f(ful, "floor"), full_not_moved=f(ful, "not_moved"),
                         empty_peak_N_median=float(np.median([c["f_pad_max_N"] for c in emp])),
                         full_peak_N_median=float(np.median([c["f_pad_max_N"] for c in ful]))))
    # closed-loop grip MAE vs g_planned, per phase group (R1 rows)
    mae = {}
    for x in evals:
        if x["mode"] != "R1":
            continue
        for key, (n, sa, ss) in x["err"].items():
            g, can = key.split("|")
            a = mae.setdefault((x["model"], x["epoch"], g, can), [0, 0.0, 0.0])
            a[0] += n; a[1] += sa; a[2] += ss
    mrows = [dict(**parse_model(m), model=m, epoch=e, phase=g, can=c, n=a[0], mae_mm=a[1] / a[0], signed_mm=a[2] / a[0])
             for (m, e, g, c), a in sorted(mae.items())]
    tot = {}
    for (m, e, g, c), a in mae.items():
        t = tot.setdefault((m, e), [0, 0.0])
        t[0] += a[0]; t[1] += a[1]
    for s in summ:
        t = tot.get((s["model"], s["epoch"]))
        s["r1_grip_mae_mm"] = t[1] / t[0] if (t and s["mode"] == "R1") else None
    write_rows(run, summ, f"summary_{tag}.csv")
    if mrows:
        write_rows(run, mrows, f"closed_loop_mae_{tag}.csv")
    # paired tests on "both sorted" (per episode) and on the empty can
    pair = []
    idx = {(s["model"], s["epoch"], s["mode"]): ep[(s["model"], s["epoch"], s["mode"])] for s in summ}
    for (model, e, mode), by in idx.items():
        pm = parse_model(model)
        if pm["arm"] != "dagger":
            continue
        for ref in (f"demo_r{pm['round']}_s{pm['train_seed']}", f"bc_r0_s{pm['train_seed']}"):
            if (ref, e, mode) not in idx:
                continue
            rb = idx[(ref, e, mode)]
            seeds = sorted(set(by) & set(rb))
            for what, fn in (("both", lambda d: d["can_empty"]["outcome"] == "sorted" and d["can_full"]["outcome"] == "sorted"),
                             ("empty", lambda d: d["can_empty"]["outcome"] == "sorted"),
                             ("full", lambda d: d["can_full"]["outcome"] == "sorted")):
                a = [fn(by[s]) for s in seeds]
                b = [fn(rb[s]) for s in seeds]
                pair.append(dict(a=model, b=ref, epoch=e, mode=mode, metric=what, n=len(seeds),
                                 a_rate=float(np.mean(a)), b_rate=float(np.mean(b)), **mcnemar(a, b)))
    write_rows(run, pair, f"paired_{tag}.csv")
    return summ, pair


def loop_gain(run, models, n_seeds=10):
    """d(grip)/d(finger) on R0 states (L2-D2's R0 traces, same Mac), epoch 10, as L2-D2 section 5."""
    import pickle
    from panda_core.learning import diag
    cans = []
    for s in range(DEV[0], DEV[0] + n_seeds):
        cans += [(("can_empty", "can_full")[i], c) for i, c in enumerate(pickle.load(open(R0_TRACES / f"{s}.pkl", "rb")))]
    rows = []
    for m in models:
        pol = _pol(run / "models" / m / f"policy_e{EPOCHS}.npz")
        acc = {}
        for can, c in cans:
            ks, X = diag.windows(c["obs"])
            g0, _ = diag.forward(pol, X)
            X2 = X.copy()
            X2[:, :, 7] += 5e-4
            g1, _ = diag.forward(pol, X2)
            ok = (g0 < 0.0399) & (g1 < 0.0399) & (g0 > 1e-4) & (g1 > 1e-4)
            ph = _grp(c["phase"][ks])
            for G in set(ph.tolist()):
                mm = (ph == G) & ok
                acc.setdefault((G, can), []).append((g1[mm] - g0[mm]) / 5e-4)
        for (G, can), L in sorted(acc.items()):
            g = np.concatenate(L)
            if len(g):
                rows.append(dict(**parse_model(m), model=m, phase=G, can=can, n=len(g), gain_p50=float(np.median(g))))
    write_rows(run, rows, "loop_gain.csv")
    return rows


# --- commands -------------------------------------------------------------------------------------------
def cmd_run(a):
    global LOG
    from panda_core.learning import bc, dagger
    seeds_cfg = check_seeds()
    tr, va, norm, sp = base_sets()
    dev = list(range(DEV[0], DEV[0] + (a.n or DEV[1])))
    cfg = dict(plan="docs/L2_DAGGER_PLAN.md", demo_run=str(DEMO.relative_to(ROOT)), split=sp, train_seeds=TRAIN_SEEDS,
               rounds=ROUNDS, episodes_per_round=EPISODES_PER_ROUND, epochs=EPOCHS, checkpoints=CKPTS,
               collect_policy_epoch=COLLECT_POLICY_EPOCH, dev_seeds=[dev[0], dev[-1]], final_seeds=list(FINAL),
               demo_pool=list(DEMO_POOL), modes=MODES, sampler="F0", lr=1e-3, batch=256, beta=0,
               collection="BC grip, expert trigger and arm; labels g_planned + expert trigger label",
               truncation="empty: pad > 20 N; retry (attempt > 0); floor: after the last pad contact",
               norm="fitted once on the base train windows, frozen", seeds=seeds_cfg)
    run = create_run("l2_dagger", cfg)
    LOG = run / "log.txt"
    log(f"run dir {run}")
    # expert-demo pool (the BC+demo arm)
    (run / "demo_pool").mkdir()
    pool_seeds = list(range(DEMO_POOL[0], DEMO_POOL[0] + DEMO_POOL[1]))
    log(f"expert demo pool: {len(pool_seeds)} episodes")
    res = run_pool([dict(kind="expert", seed=s, out=str(run / "demo_pool" / f"{s}.npz")) for s in pool_seeds])
    write_rows(run, [dict(seed=x["seed"], **c) for x in res for c in x["rows"]], "demo_pool.csv")
    w_demo = bc.Windows(run / "demo_pool", pool_seeds)
    log(f"demo pool windows: {len(w_demo)}")
    # round 0
    metas, labels, collection, evals = [], [], [], []
    for s in TRAIN_SEEDS:
        metas.append(train_model(run, model_name("bc", 0, s), tr, va, s, norm))
    log("round 0 trained; evaluating")
    evals += run_pool(eval_tasks(run, [model_name("bc", 0, s) for s in TRAIN_SEEDS], dev))
    summarise(run, evals, "dev")
    parts = {s: [] for s in TRAIN_SEEDS}          # DAgger windows sets per training seed
    for r in range(1, ROUNDS + 1):
        log(f"round {r}: collecting with the round {r - 1} policies")
        tasks = []
        for s in TRAIN_SEEDS:
            prev = model_name("dagger", r - 1, s)
            d = run / "dagger_eps" / f"r{r}_s{s}"
            d.mkdir(parents=True)
            for cs in collect_seeds(r):
                tasks.append(dict(kind="collect", seed=cs, train_seed=s, round=r, model=prev,
                                  policy=str(run / "models" / prev / f"policy_e{COLLECT_POLICY_EPOCH}.npz"),
                                  out=str(d / f"{cs}.npz")))
        res = run_pool(tasks)
        for x in res:
            for i in x["info"]:
                collection.append(dict(round=r, train_seed=x["train_seed"], **i))
        write_rows(run, collection, "collection.csv")
        new_models = []
        for s in TRAIN_SEEDS:
            wd = bc.Windows(run / "dagger_eps" / f"r{r}_s{s}", collect_seeds(r))
            parts[s].append(wd)
            n_dag = sum(len(w) for w in parts[s])
            keep = dagger.demo_subset(w_demo, n_dag, s)
            dag_train = dagger.Pooled([(tr, None)] + [(w, None) for w in parts[s]])
            demo_train = dagger.Pooled([(tr, None), (w_demo, keep)])
            assert len(dag_train) == len(demo_train), "label counts differ"
            md = train_model(run, model_name("dagger", r, s), dag_train, va, s, norm)
            mo = train_model(run, model_name("demo", r, s), demo_train, va, s, norm)
            assert md["steps"] == mo["steps"] and md["init_sha256"] == mo["init_sha256"] and md["norm_sha256"] == mo["norm_sha256"]
            metas += [md, mo]
            labels.append(dict(round=r, train_seed=s, base_windows=len(tr), added_windows=n_dag, total=len(dag_train),
                               steps=md["steps"], new_this_round=len(wd)))
            new_models += [md["model"], mo["model"]]
        write_rows(run, labels, "labels.csv")
        log(f"round {r} trained ({labels[-1]['total']} windows for seed {TRAIN_SEEDS[-1]}); evaluating")
        evals += run_pool(eval_tasks(run, new_models, dev))
        summ, _ = summarise(run, evals, "dev")
        if r == 1:
            stop = stop_rule(summ)
            log(f"stop rule after round 1: {stop}")
            (run / "stop_rule.json").write_text(json.dumps(stop, indent=1, default=float))
            if stop["stop"]:
                log("stopping after round 1 (plan section 5)")
                break
    import pickle
    with open(run / "evals_dev.pkl", "wb") as f:
        pickle.dump(evals, f)
    finish(run, labels)
    log(f"done: {run}")


def stop_rule(summ):
    """Plan section 5: stop if DAgger's closed-loop (R1) grip MAE at epoch 10 does not go down from round 0
    to round 1 (median over the training seeds)."""
    g = lambda arm, r: [s["r1_grip_mae_mm"] for s in summ if s["arm"] == arm and s["round"] == r and s["epoch"] == EPOCHS
                        and s["mode"] == "R1"]
    r0, r1 = [float(x) for x in g("bc", 0)], [float(x) for x in g("dagger", 1)]
    m0, m1 = float(np.median(r0)), float(np.median(r1))
    return dict(round0_mae_mm=r0, round1_mae_mm=r1, median0=m0, median1=m1, stop=not (m1 < m0))


def cmd_final(a):
    global LOG
    import pickle
    run = Path(a.run)
    LOG = run / "log.txt"
    if (run / "evals_final.pkl").exists():
        raise SystemExit("final seeds already evaluated (plan: run once)")
    last = max(int(p.name.split("_")[1][1:]) for p in (run / "models").glob("dagger_r*"))
    models = [model_name(arm, last, s) for arm in ("dagger", "demo") for s in TRAIN_SEEDS] + \
             [model_name("bc", 0, s) for s in TRAIN_SEEDS]
    seeds = list(range(FINAL[0], FINAL[0] + FINAL[1]))
    log(f"final seeds {seeds[0]}-{seeds[-1]}: round {last}, epoch {EPOCHS}, {len(models)} models, R3x")
    ev = run_pool(eval_tasks(run, models, seeds, modes=("R3x",), ckpts=(EPOCHS,)))
    with open(run / "evals_final.pkl", "wb") as f:
        pickle.dump(ev, f)
    summarise(run, ev, "final")
    log("final done")


def finish(run, labels=None, evals_n=None):
    """Outputs written after the rollouts: models.csv, loop gain, stop rule (if not written), metrics.
    Reads only saved files (models/*/meta.json, summary_dev.csv, labels.csv)."""
    metas = [json.load(open(p)) for p in sorted((run / "models").glob("*/meta.json"))]
    write_rows(run, [{k: v for k, v in m.items() if k != "epochs"} for m in metas], "models.csv")
    loop_gain(run, [m["model"] for m in metas])
    summ = []
    for r in csv.DictReader(open(run / "summary_dev.csv")):
        r.update(round=int(r["round"]), epoch=int(r["epoch"]),
                 r1_grip_mae_mm=float(r["r1_grip_mae_mm"]) if r["r1_grip_mae_mm"] else None)
        summ.append(r)
    if not (run / "stop_rule.json").exists() and any(s["arm"] == "dagger" for s in summ):
        (run / "stop_rule.json").write_text(json.dumps(stop_rule(summ), indent=1, default=float))
    labels = labels or list(csv.DictReader(open(run / "labels.csv")))
    write_metrics(run, dict(models=len(metas), labels=labels, stop_rule=json.load(open(run / "stop_rule.json")),
                            rounds_run=max(s["round"] for s in summ)))


def cmd_finish(a):
    finish(Path(a.run))
    print("finished", a.run)


def cmd_analyse(a):
    import pickle
    run = Path(a.run)
    ev = pickle.load(open(run / "evals_dev.pkl", "rb"))
    summarise(run, ev, "dev")
    if (run / "evals_final.pkl").exists():
        summarise(run, pickle.load(open(run / "evals_final.pkl", "rb")), "final")
    print("analysed", run)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--n", type=int, default=None, help="dev seeds (default 100)")
    p = sub.add_parser("final"); p.add_argument("run")
    p = sub.add_parser("analyse"); p.add_argument("run")
    p = sub.add_parser("finish"); p.add_argument("run")
    a = ap.parse_args()
    dict(run=cmd_run, final=cmd_final, analyse=cmd_analyse, finish=cmd_finish)[a.cmd](a)


if __name__ == "__main__":
    main()
