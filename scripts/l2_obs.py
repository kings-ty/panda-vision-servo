"""L2-F (docs/L2_OBS_PLAN.md): does the grip policy lack the controller's phase and the time in it?

    python scripts/l2_obs.py run              # train A (check), B, C x 3 seeds; dev seeds 11600-11699, epochs 3/5/10, R1 then R3x
    python scripts/l2_obs.py final RUN        # final seeds 11800-11899, epoch 10, R1 and R3x (run once)
    python scripts/l2_obs.py analyse RUN      # re-summarise the saved rollouts

A: the window only (L2-E round 0; retrained here only to check that it reproduces L2-E's checkpoints
bit for bit, then those checkpoints are evaluated). B: A + phase one-hot. C: B + time in phase.
Same data, frozen normalisation, F0 sampler, seeds, updates and sampled batches; B and C start from
A's initial weights with zero weights on the new inputs.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

DEMO = ROOT / "runs/2026-12-31_l2_demos_s11000_n20"
L2E = ROOT / "runs/2027-01-01_l2_dagger"
R0_TRACES = ROOT / "runs/2027-01-01_l2_grip_s11600_n100/r0_traces"     # L2-D2, not committed (local)
TRAIN_SEEDS = (42, 123, 2026)
CONDS = ("A", "B", "C")
EPOCHS = 10
CKPTS = (3, 5, 10)
DEV = (11600, 100)
FINAL = (11800, 100)
MODES = ("R1", "R3x")                    # R1: BC grip + expert trigger (first); R3x: BC grip + BC trigger
PAIRS = (("C", "B"), ("B", "A"), ("C", "A"))
POOL = 7
LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def check_seeds():
    from panda_core.learning import bc
    sp = bc.split_seeds(range(11000, 11020))
    sets = dict(train=set(sp["train"]), val=set(sp["val"]), test=set(sp["test"]),
                dev=set(range(DEV[0], DEV[0] + DEV[1])), final=set(range(FINAL[0], FINAL[0] + FINAL[1])))
    for a in sets:
        for b in sets:
            if a < b:
                assert not (sets[a] & sets[b]), f"seed overlap {a}/{b}"
    return {k: sorted(v) if len(v) < 20 else [min(v), max(v)] for k, v in sets.items()}


def model_name(cond, seed):
    return f"{cond}_s{seed}"


def policy_path(run, cond, seed, epoch):
    return run / "models" / model_name(cond, seed) / f"policy_e{epoch}.npz"


# --- workers ---------------------------------------------------------------------------------------------
def _task(a):
    t0 = time.perf_counter()
    from l2_dagger import _grp
    from panda_core.learning import bc, grip_diag as gd, obs_ext
    pol = obs_ext.ExtPolicy(bc.load_npz(a["policy"]))
    rows, cans = gd.run(a["seed"], pol, handover="start", trig="bc" if a["mode"] == "R3x" else "expert")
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
    done, out = 0, []
    with mp.get_context("spawn").Pool(POOL) as p:
        it = p.imap_unordered(_task, tasks, chunksize=1)
        while done < len(tasks):
            try:
                r = it.next(timeout=beat_s)
            except mp.TimeoutError:
                idle = time.time() - last_done
                log(f"heartbeat: {done}/{len(tasks)} done, {idle:.0f} s since the last result")
                if idle > stall_s:
                    p.terminate()
                    raise RuntimeError("pool stalled")
                continue
            done += 1
            last_done = time.time()
            out.append(r)
            if time.time() - last_beat >= beat_s or done == len(tasks):
                el = time.time() - t0
                log(f"progress: {done}/{len(tasks)} ({r['model']} e{r['epoch']} {r['mode']} {r['seed']}), "
                    f"elapsed {el:.0f} s, eta {el / done * (len(tasks) - done):.0f} s")
                last_beat = time.time()
    return out


# --- training ---------------------------------------------------------------------------------------------
def data():
    from panda_core.learning import bc, obs_ext
    sp = json.load(open(DEMO / "metrics.json"))["split"]
    assert sp == bc.split_seeds(range(11000, 11020))
    tr = obs_ext.attach_features(bc.Windows(DEMO / "episodes", sp["train"]), DEMO / "episodes")
    va = obs_ext.attach_features(bc.Windows(DEMO / "episodes", sp["val"]), DEMO / "episodes")
    assert tuple(sorted(set(tr.phase.tolist()))) == obs_ext.PHASES
    return tr, va, bc.Norm.fit(tr), sp


def init_sha(model):
    h = hashlib.sha256()
    for v in model.state_dict().values():
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def train_model(run, cond, train, val, seed, base_norm):
    from panda_core.learning import bc, obs_ext
    norm = obs_ext.ExtNorm.fit(base_norm, cond, train)
    t = obs_ext.trainer(cond, train, val, seed, norm)
    out = run / "models" / model_name(cond, seed)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(model=model_name(cond, seed), cond=cond, seed=seed, windows=len(train), inputs=int(t.model.net[0].in_features),
                init_sha256=init_sha(t.model), e_mean=norm.e_mean, e_std=norm.e_std, epochs=[])
    for _ in range(EPOCHS):
        st = t.run_epoch()
        v = t.evaluate(val)
        meta["epochs"].append(dict(epoch=st["epoch"], steps=st["optimizer_steps"], idx_sha256=st["idx_sha256"],
                                   train_loss=st["train_loss"], val_loss=v["loss"], val_grip_mae_mm=v["grip_mae_mm"],
                                   val_trig_acc=v["trig_acc"],
                                   val_by_phase={p: dict(grip_mae_mm=b["grip_mae_mm"], trig_acc=b["trig_acc"]) for p, b in v["by_phase"].items()}))
        if t.epoch in CKPTS:
            bc.save_npz(out / f"policy_e{t.epoch}.npz", obs_ext.export(t, norm))
    meta["steps"] = t.steps
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    return meta


def check_a_reproduces(run, seed):
    """A retrained here equals L2-E's round-0 checkpoint (epoch 10; 3 and 5 where L2-E kept them)."""
    from panda_core.learning import bc
    out = {}
    for e in CKPTS:
        ref = L2E / "models" / f"bc_r0_s{seed}" / f"policy_e{e}.npz"
        if not ref.exists():
            out[e] = "no L2-E file"
            continue
        a, b = bc.load_npz(policy_path(run, "A", seed, e)), bc.load_npz(ref)
        same = all(np.array_equal(a[k], b[k]) for k in b)
        out[e] = "identical" if same else "DIFFERENT"
        assert same, f"A seed {seed} epoch {e} differs from L2-E"
    return out


# --- evaluation and analysis ---------------------------------------------------------------------------------
def eval_tasks(run, seeds, ckpts, modes=MODES):
    return [dict(model=model_name(c, s), cond=c, train_seed=s, epoch=e, mode=m, seed=sd,
                 policy=str(policy_path(run, c, s, e)))
            for m in modes for e in ckpts for c in CONDS for s in TRAIN_SEEDS for sd in seeds]


def summarise(run, evals, tag):
    from l2_diag import mcnemar
    rows = [dict(model=x["model"], cond=x["cond"], train_seed=x["train_seed"], epoch=x["epoch"], mode=x["mode"],
                 seed=x["seed"], **c) for x in evals for c in x["rows"]]
    write_rows(run, rows, f"eval_{tag}.csv")
    ep = {}
    for r in rows:
        ep.setdefault((r["cond"], r["train_seed"], r["epoch"], r["mode"]), {}).setdefault(r["seed"], {})[r["can"]] = r
    mae = {}
    for x in evals:
        if x["mode"] != "R1":
            continue
        for key, (n, sa, _) in x["err"].items():
            a = mae.setdefault((x["cond"], x["train_seed"], x["epoch"]), [0, 0.0])
            a[0] += n; a[1] += sa
    both = lambda d: d["can_empty"]["outcome"] == "sorted" and d["can_full"]["outcome"] == "sorted"
    summ = []
    for (c, s, e, m), by in sorted(ep.items()):
        sd = sorted(by)
        f = lambda can, o: float(np.mean([by[x][can]["outcome"] == o for x in sd]))
        t = mae.get((c, s, e))
        summ.append(dict(cond=c, train_seed=s, epoch=e, mode=m, n=len(sd), both_sorted=float(np.mean([both(by[x]) for x in sd])),
                         empty_sorted=f("can_empty", "sorted"), empty_crushed=f("can_empty", "crushed"),
                         empty_not_moved=f("can_empty", "not_moved"), full_sorted=f("can_full", "sorted"),
                         full_floor=f("can_full", "floor"), full_not_moved=f("can_full", "not_moved"),
                         r1_grip_mae_mm=(t[1] / t[0]) if (t and m == "R1") else None))
    write_rows(run, summ, f"summary_{tag}.csv")
    pair = []
    for (c, s, e, m), by in sorted(ep.items()):
        for a_c, b_c in PAIRS:
            if c != a_c or (b_c, s, e, m) not in ep:
                continue
            rb = ep[(b_c, s, e, m)]
            sd = sorted(set(by) & set(rb))
            for what, fn in (("both", both), ("empty", lambda d: d["can_empty"]["outcome"] == "sorted"),
                             ("full", lambda d: d["can_full"]["outcome"] == "sorted")):
                xa, xb = [fn(by[x]) for x in sd], [fn(rb[x]) for x in sd]
                pair.append(dict(a=a_c, b=b_c, train_seed=s, epoch=e, mode=m, metric=what, n=len(sd),
                                 a_rate=float(np.mean(xa)), b_rate=float(np.mean(xb)), **mcnemar(xa, xb)))
    write_rows(run, pair, f"paired_{tag}.csv")
    return summ, pair


def loop_gain(run, n_seeds=10):
    """d(grip)/d(finger) on L2-D2's R0 states at epoch 10 (as L2-E), with each state's own phase and time in phase."""
    from l2_dagger import _grp
    from panda_core.learning import bc, diag, obs_ext
    from panda_core.sim.robot import CONTROL_DT
    if not R0_TRACES.exists():
        log(f"loop gain skipped: {R0_TRACES} not present")
        return []
    cans = []
    for s in range(DEV[0], DEV[0] + n_seeds):
        cans += [(("can_empty", "can_full")[i], c) for i, c in enumerate(pickle.load(open(R0_TRACES / f"{s}.pkl", "rb")))]
    rows = []
    for cond in CONDS:
        for seed in TRAIN_SEEDS:
            pol = obs_ext.ExtPolicy(bc.load_npz(policy_path(run, cond, seed, EPOCHS)))
            acc = {}
            for can, c in cans:
                ks, X = diag.windows(c["obs"])
                el = obs_ext.elapsed(c["phase"], c["attempt"], np.arange(len(c["phase"])) * CONTROL_DT)[ks]
                pid = np.array([obs_ext.phase_id(p) for p in c["phase"][ks]])
                g0 = pol.forward_batch(X, pid, el)[0]
                X2 = X.copy()
                X2[:, :, 7] += 5e-4
                g1 = pol.forward_batch(X2, pid, el)[0]
                ok = (g0 < 0.0399) & (g1 < 0.0399) & (g0 > 1e-4) & (g1 > 1e-4)
                ph = _grp(c["phase"][ks])
                for G in set(ph.tolist()):
                    mm = (ph == G) & ok
                    acc.setdefault((G, can), []).append((g1[mm] - g0[mm]) / 5e-4)
            for (G, can), L in sorted(acc.items()):
                g = np.concatenate(L)
                if len(g):
                    rows.append(dict(cond=cond, train_seed=seed, phase=G, can=can, n=len(g), gain_p50=float(np.median(g))))
    write_rows(run, rows, "loop_gain.csv")
    return rows


def criteria(run):
    """Frozen criteria 1-3 (plan). Final-seed direction is added once the final run exists."""
    import csv
    def load(tag):
        p = run / f"paired_{tag}.csv"
        return list(csv.DictReader(open(p))) if p.exists() else []
    dev, fin = load("dev"), load("final")
    def sel(rows, a, b, mode, metric="both"):
        return {int(r["train_seed"]): r for r in rows if r["a"] == a and r["b"] == b and r["mode"] == mode
                and int(r["epoch"]) == EPOCHS and r["metric"] == metric}
    out = {}
    for name, (a, b) in (("time_helps_C_gt_B", ("C", "B")), ("phase_helps_B_gt_A", ("B", "A"))):
        d = sel(dev, a, b, "R1")
        f = sel(fin, a, b, "R1")
        sig = [s for s, r in d.items() if float(r["p"]) < 0.05 and float(r["a_rate"]) > float(r["b_rate"])]
        same_dir = {s: (float(f[s]["a_rate"]) > float(f[s]["b_rate"])) if s in f else None for s in sig}
        holds = len(sig) >= 2 and (all(v for v in same_dir.values()) if f else None)
        r3 = sel(dev, a, b, "R3x")
        worse = [s for s, r in r3.items() if float(r["p"]) < 0.05 and float(r["a_rate"]) < float(r["b_rate"])]
        out[name] = dict(dev_r1_significant_seeds=sig, final_same_direction=same_dir, holds=holds,
                         r3x_significantly_worse_seeds=worse,
                         dev_r1={s: dict(a=float(r["a_rate"]), b=float(r["b_rate"]), p=float(r["p"])) for s, r in d.items()},
                         dev_r3x={s: dict(a=float(r["a_rate"]), b=float(r["b_rate"]), p=float(r["p"])) for s, r in r3.items()})
    return out


# --- commands ---------------------------------------------------------------------------------------------
def cmd_run(a):
    global LOG
    seeds_cfg = check_seeds()
    tr, va, norm, sp = data()
    dev = list(range(DEV[0], DEV[0] + (a.n or DEV[1])))
    from panda_core.learning import obs_ext
    cfg = dict(plan="docs/L2_OBS_PLAN.md", demo_run=str(DEMO.relative_to(ROOT)), split=sp, conds=CONDS,
               inputs={c: 210 + obs_ext.EXTRA[c] for c in CONDS}, phases=list(obs_ext.PHASES) + ["other"],
               train_seeds=TRAIN_SEEDS, epochs=EPOCHS, checkpoints=CKPTS, dev_seeds=[dev[0], dev[-1]], final_seeds=list(FINAL),
               modes=MODES, sampler="F0", lr=1e-3, batch=256, norm="window: frozen L2 train fit; time in phase: train mean/std; one-hot unscaled",
               a_model="L2-E round 0 (runs/2027-01-01_l2_dagger/models/bc_r0_s*), retrained here and checked identical",
               seeds=seeds_cfg)
    run = create_run("l2_obs", cfg)
    LOG = run / "log.txt"
    log(f"run dir {run}; train windows {len(tr)}, val {len(va)}")
    metas, checks = [], {}
    for s in TRAIN_SEEDS:
        for c in CONDS:
            metas.append(train_model(run, c, tr, va, s, norm))
        checks[s] = check_a_reproduces(run, s)
        ms = [m for m in metas if m["seed"] == s]
        for e in range(EPOCHS):
            assert len({m["epochs"][e]["idx_sha256"] for m in ms}) == 1, f"sampled batches differ, seed {s} epoch {e + 1}"
        log(f"seed {s}: trained A/B/C; A vs L2-E {checks[s]}; batches identical across A/B/C; "
            f"val grip MAE e10 " + ", ".join(f"{m['cond']} {m['epochs'][-1]['val_grip_mae_mm']:.3f} mm" for m in ms))
    write_rows(run, [{k: v for k, v in m.items() if k != "epochs"} for m in metas], "models.csv")
    write_rows(run, [dict(cond=m["cond"], seed=m["seed"], **{k: v for k, v in e.items() if k != "val_by_phase"})
                     for m in metas for e in m["epochs"]], "training.csv")
    evals = []
    for mode in MODES:
        log(f"dev evaluation {mode}: {len(CONDS) * len(TRAIN_SEEDS) * len(CKPTS) * len(dev)} rollouts")
        evals += run_pool(eval_tasks(run, dev, CKPTS, modes=(mode,)))
        with open(run / "evals_dev.pkl", "wb") as f:
            pickle.dump(evals, f)
        summarise(run, evals, "dev")
    loop_gain(run)
    write_metrics(run, dict(a_reproduces_l2e=checks, criteria_dev=criteria(run), rollouts_dev=len(evals)))
    log(f"done: {run}")


def cmd_final(a):
    global LOG
    run = Path(a.run)
    LOG = run / "log.txt"
    if (run / "evals_final.pkl").exists():
        raise SystemExit("final seeds already evaluated (plan: run once)")
    seeds = list(range(FINAL[0], FINAL[0] + FINAL[1]))
    log(f"final seeds {seeds[0]}-{seeds[-1]}, epoch {EPOCHS}, {MODES}")
    ev = run_pool(eval_tasks(run, seeds, (EPOCHS,)))
    with open(run / "evals_final.pkl", "wb") as f:
        pickle.dump(ev, f)
    summarise(run, ev, "final")
    m = json.load(open(run / "metrics.json"))
    m.update(criteria=criteria(run), rollouts_final=len(ev))
    write_metrics(run, m)
    log("final done")


def cmd_analyse(a):
    run = Path(a.run)
    summarise(run, pickle.load(open(run / "evals_dev.pkl", "rb")), "dev")
    if (run / "evals_final.pkl").exists():
        summarise(run, pickle.load(open(run / "evals_final.pkl", "rb")), "final")
    print(json.dumps(criteria(run), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--n", type=int, default=None, help="dev seeds (default 100)")
    p = sub.add_parser("final"); p.add_argument("run")
    p = sub.add_parser("analyse"); p.add_argument("run")
    a = ap.parse_args()
    dict(run=cmd_run, final=cmd_final, analyse=cmd_analyse)[a.cmd](a)


if __name__ == "__main__":
    main()
