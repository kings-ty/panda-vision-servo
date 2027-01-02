"""L2-G (docs/L2_DART_PLAN.md): data audit and DART (noise-injected) demonstrations for the grip head.

    python scripts/l2_dart.py run            # sigma gate + collection, train AD/CD, reuse check, dev eval, audit
    python scripts/l2_dart.py final RUN      # final seeds 11800-11899 (only if criterion 1 or 2 holds on dev)
    python scripts/l2_dart.py analyse RUN    # re-summarise saved rollouts
    python scripts/l2_dart.py release RUN    # correction: was the can released by the policy? (epoch 10, dev + final)

Conditions: A0 / C0 = clean demonstrations (the L2-F A and C checkpoints, rollouts reused after a check),
AD / CD = DART demonstrations of the same 14 train scenes, same inputs (A: window; C: + phase + time in phase),
same initial weights, frozen clean normalisation, F0 sampler, 2,260 steps (an epoch = 57,735 draws).
"""
import argparse
import csv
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
import l2_obs  # noqa: E402

DEMO = l2_obs.DEMO
OBS_RUN = ROOT / "runs/2027-01-01_l2_obs"
TRAIN_SEEDS = (42, 123, 2026)
EPOCHS, CKPTS = 10, (3, 5, 10)
DRAW_N = 57735                         # clean train windows: one epoch = 226 steps for every condition
DEV, FINAL = (11600, 100), (11800, 100)
MODES = ("R1", "R3x")
CLEAN = {"A0": "A", "C0": "C"}         # label -> L2-F condition
DARTC = {"AD": "A", "CD": "C"}         # label -> input condition
PAIRS = (("AD", "A0"), ("CD", "C0"), ("CD", "AD"))
AUDIT_SEEDS = list(range(11600, 11610))
POOL = l2_obs.POOL
LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def policy_path(run, label, seed, epoch):
    if label in CLEAN:
        return OBS_RUN / "models" / f"{CLEAN[label]}_s{seed}" / f"policy_e{epoch}.npz"
    return Path(run) / "models" / f"{label}_s{seed}" / f"policy_e{epoch}.npz"


# --- workers ---------------------------------------------------------------------------------------------
def _collect(a):
    from panda_core.learning import bc, dart
    rows, ep, info, _ = dart.collect(a["seed"], a["sigma"])
    bc.save_episode(Path(a["out"]) / f"{a['seed']}.npz", ep)
    return dict(a, info=info, outcomes=[r["outcome_s3"] for r in rows])


def _states(a):
    """Closed-loop states of a policy (R1) for the coverage audit: per can, windows and phase."""
    from panda_core.learning import bc, diag, grip_diag as gd, obs_ext
    pol = obs_ext.ExtPolicy(bc.load_npz(a["policy"]))
    _, cans = gd.run(a["seed"], pol, handover="start", trig="expert")
    out = []
    for c in cans:
        ks, X = diag.windows(c["obs"])
        out.append(dict(X=X.astype(np.float32), phase=c["phase"][ks]))
    return dict(a, cans=out)


def _release(a):
    """Did the policy itself let go? The episode's end opens the hand before classify() (eval/sort.py), so a can
    still held through RETREAT can be counted "sorted". Per can: pad force at its last RETREAT tick and the
    command at its last RELEASE tick."""
    from panda_core.learning import bc, grip_diag as gd, obs_ext
    pol = obs_ext.ExtPolicy(bc.load_npz(a["policy"]))
    rows, cans = gd.run(a["seed"], pol, handover="start", trig="bc" if a["mode"] == "R3x" else "expert")
    out = []
    for r, c in zip(rows, cans):
        k = [j for j, p in enumerate(c["phase"]) if p == "RETREAT"]
        kr = [j for j, p in enumerate(c["phase"]) if p == "RELEASE"]
        pad_end = float(c["pad"][k[-1]]) if k else None
        out.append(dict(can=r["can"], outcome=r["outcome_s3"], reached_retreat=bool(k),
                        pad_end_retreat_N=pad_end, cmd_end_release_mm=float(c["cmd"][kr[-1]] * 1e3) if kr else None,
                        released=bool(k) and pad_end <= RELEASE_N))
    return dict(a, rows=out)


RELEASE_N = 1.0                       # pad force at the end of RETREAT at or below this: the hand let go


def pool_map(fn, tasks, label):
    t0 = time.time()
    out = []
    with mp.get_context("spawn").Pool(POOL) as p:
        for i, r in enumerate(p.imap_unordered(fn, tasks, chunksize=1), 1):
            out.append(r)
            if i % 7 == 0 or i == len(tasks):
                log(f"{label}: {i}/{len(tasks)}, {time.time() - t0:.0f} s")
    return out


# --- collection (sigma gate) -----------------------------------------------------------------------------
def collect(run, train_seeds):
    from panda_core.learning import dart
    tried = []
    for sigma in dart.SIGMAS_M:
        out = run / "dart_eps" / f"sigma_{sigma * 1e3:.0f}mm"
        out.mkdir(parents=True, exist_ok=True)
        res = pool_map(_collect, [dict(seed=s, sigma=sigma, out=str(out)) for s in train_seeds], f"collect sigma {sigma * 1e3:.0f} mm")
        info = [x for r in sorted(res, key=lambda r: r["seed"]) for x in r["info"]]
        uncut = float(np.mean([x["cut_reason"] == "none" for x in info]))
        tried.append(dict(sigma_mm=sigma * 1e3, uncut_frac=uncut, cans=len(info),
                          cut_reasons={k: sum(x["cut_reason"] == k for x in info) for k in ("none", "crush", "retry", "floor")},
                          labelled=int(sum(x["labelled"] for x in info))))
        write_rows(run, [dict(x, sigma_mm=sigma * 1e3) for x in info], f"collection_sigma_{sigma * 1e3:.0f}mm.csv")
        log(f"sigma {sigma * 1e3:.0f} mm: {uncut:.2f} of cans not truncated, {tried[-1]['cut_reasons']}")
        if uncut >= dart.MIN_UNCUT:
            return sigma, out, tried
    log("no sigma reached the 80% rule: 1 mm used (plan)")
    return dart.SIGMAS_M[-1], run / "dart_eps" / "sigma_1mm", tried


# --- training ---------------------------------------------------------------------------------------------
def train(run, label, cond, tr, va, seed, base, e_norm):
    from panda_core.learning import bc, obs_ext
    norm = obs_ext.ExtNorm(base, cond, *e_norm)
    t = obs_ext.trainer(cond, tr, va, seed, norm)
    t.draw_n = DRAW_N
    out = run / "models" / f"{label}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(model=f"{label}_s{seed}", label=label, cond=cond, seed=seed, windows=len(tr), inputs=int(t.model.net[0].in_features),
                init_sha256=l2_obs.init_sha(t.model), e_mean=norm.e_mean, e_std=norm.e_std, epochs=[])
    for _ in range(EPOCHS):
        st = t.run_epoch()
        v = t.evaluate(va)
        meta["epochs"].append(dict(epoch=st["epoch"], steps=st["optimizer_steps"], train_loss=st["train_loss"],
                                   val_loss=v["loss"], val_grip_mae_mm=v["grip_mae_mm"], val_trig_acc=v["trig_acc"],
                                   unique_window_frac=st["unique_window_frac"]))
        if t.epoch in CKPTS:
            bc.save_npz(out / f"policy_e{t.epoch}.npz", obs_ext.export(t, norm))
    meta["steps"] = t.steps
    ref = json.load(open(OBS_RUN / "models" / f"{cond}_s{seed}" / "meta.json"))
    meta["same_init_as_clean"] = meta["init_sha256"] == ref["init_sha256"]
    meta["clean_steps"] = ref["steps"]
    assert meta["steps"] == ref["steps"] == 2260, "update count differs from the clean model"
    assert meta["same_init_as_clean"], "initial weights differ from the clean model"
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    return meta


# --- evaluation -------------------------------------------------------------------------------------------
def tasks(run, labels, seeds, ckpts, modes):
    return [dict(model=f"{lb}_s{s}", cond=lb, train_seed=s, epoch=e, mode=m, seed=sd, policy=str(policy_path(run, lb, s, e)))
            for m in modes for e in ckpts for lb in labels for s in TRAIN_SEEDS for sd in seeds]


def clean_evals(tag="dev"):
    ev = pickle.load(open(OBS_RUN / f"evals_{tag}.pkl", "rb"))
    inv = {v: k for k, v in CLEAN.items()}
    return [dict(x, cond=inv[x["cond"]], model=f"{inv[x['cond']]}_s{x['train_seed']}") for x in ev if x["cond"] in inv]


def reuse_check(run):
    """A0 and C0, epoch 10, R1, 10 dev seeds, re-run now: every outcome must equal the stored L2-F row."""
    stored = {(x["cond"], x["train_seed"], x["seed"]): x["rows"] for x in clean_evals()
              if x["mode"] == "R1" and x["epoch"] == 10 and x["seed"] in AUDIT_SEEDS}
    new = l2_obs.run_pool(tasks(run, list(CLEAN), AUDIT_SEEDS, (10,), ("R1",)))
    diff = [(x["cond"], x["train_seed"], x["seed"]) for x in new
            if x["rows"] != stored[(x["cond"], x["train_seed"], x["seed"])]]
    log(f"reuse check: {len(new)} rollouts, {len(diff)} differ from L2-F")
    return dict(n=len(new), differ=len(diff), which=diff[:10])


def summarise(run, evals, tag):
    l2_obs.PAIRS = PAIRS
    return l2_obs.summarise(run, evals, tag)


def criteria(run):
    def load(tag):
        p = run / f"paired_{tag}.csv"
        return list(csv.DictReader(open(p))) if p.exists() else []
    dev, fin = load("dev"), load("final")
    summ = list(csv.DictReader(open(run / "summary_dev.csv")))
    def sel(rows, a, b, mode):
        return {int(r["train_seed"]): r for r in rows if r["a"] == a and r["b"] == b and r["mode"] == mode
                and int(r["epoch"]) == EPOCHS and r["metric"] == "both"}
    out = {}
    for name, (a, b) in (("1_dart_helps_AD_gt_A0", ("AD", "A0")), ("2_dart_obs_helps_CD_gt_C0", ("CD", "C0"))):
        d, f, r3 = sel(dev, a, b, "R1"), sel(fin, a, b, "R1"), sel(dev, a, b, "R3x")
        sig = [s for s, r in d.items() if float(r["p"]) < 0.05 and float(r["a_rate"]) > float(r["b_rate"])]
        same = {s: (float(f[s]["a_rate"]) > float(f[s]["b_rate"])) if s in f else None for s in sig}
        spread = {}
        for s in TRAIN_SEEDS:
            v = [float(r["both_sorted"]) for r in summ if r["cond"] == a and int(r["train_seed"]) == s and r["mode"] == "R1"]
            spread[s] = max(v) - min(v) if v else None
        out[name] = dict(
            dev_r1={s: dict(a=float(r["a_rate"]), b=float(r["b_rate"]), p=float(r["p"])) for s, r in d.items()},
            dev_significant_seeds=sig, holds_dev=len(sig) >= 2,
            final_same_direction=same, holds=(len(sig) >= 2 and all(same.values())) if f else None,
            stable_3=sum(1 for v in spread.values() if v is not None and v <= 0.20) >= 2, spread_r1=spread,
            r3x_significantly_worse=[s for s, r in r3.items() if float(r["p"]) < 0.05 and float(r["a_rate"]) < float(r["b_rate"])],
            dev_r3x={s: dict(a=float(r["a_rate"]), b=float(r["b_rate"]), p=float(r["p"])) for s, r in r3.items()})
    return out


def loop_gain(run):
    l2_obs.CONDS = tuple(CLEAN) + tuple(DARTC)
    l2_obs.policy_path = lambda _run, lb, s, e: policy_path(run, lb, s, e)
    return l2_obs.loop_gain(run)


# --- audit ------------------------------------------------------------------------------------------------
def _nn(Q, R, exclude_q=None, exclude_r=None, chunk=512):
    """Nearest reference row per query (Euclidean), optionally excluding references with the same group id."""
    import torch
    Rt = torch.as_tensor(R)
    r2 = (Rt * Rt).sum(1)
    dist, arg = np.empty(len(Q), np.float32), np.empty(len(Q), np.int64)
    for b in range(0, len(Q), chunk):
        q = torch.as_tensor(Q[b:b + chunk])
        d2 = (q * q).sum(1)[:, None] + r2[None] - 2 * q @ Rt.T
        if exclude_q is not None:
            same = torch.as_tensor(exclude_q[b:b + chunk])[:, None] == torch.as_tensor(exclude_r)[None]
            d2[same] = float("inf")
        v, i = d2.min(1)
        dist[b:b + chunk], arg[b:b + chunk] = v.clamp_min(0).sqrt().numpy(), i.numpy()
    return dist, arg


def audit(run, sets, base, dart_dir):
    from l2_dagger import _grp
    X = {k: base.x(w, np.arange(len(w))).astype(np.float32) for k, w in sets.items()}
    rows = []
    # label conflict (clean and DART train)
    rng = np.random.default_rng(0)
    for name in ("clean_train", "dart_train"):
        w = sets[name]
        q = np.sort(rng.choice(len(w), min(10000, len(w)), replace=False))
        d, j = _nn(X[name][q], X[name], w.episode[q], w.episode)
        dg = np.abs(w.grip[q] - w.grip[j]) * 1e3
        ph = _grp(w.phase[q])
        for G in ["all"] + sorted(set(ph.tolist())):
            m = np.ones(len(q), bool) if G == "all" else ph == G
            rows.append(dict(measure="label_conflict", data=name, phase=G, n=int(m.sum()), nn_dist_p50=float(np.median(d[m])),
                             dgrip_mm_p50=float(np.median(dg[m])), dgrip_gt_1mm=float((dg[m] > 1).mean())))
    # finger shortcut
    for name in ("clean_train", "dart_train"):
        w = sets[name]
        f = w.obs[w.hist[:, -1], 7]
        ph = _grp(w.phase)
        for G in ["all"] + sorted(set(ph.tolist())):
            m = np.ones(len(w), bool) if G == "all" else ph == G
            A = np.c_[f[m], np.ones(m.sum())]
            coef = np.linalg.lstsq(A, w.grip[m], rcond=None)[0]
            rows.append(dict(measure="finger_shortcut", data=name, phase=G, n=int(m.sum()),
                             copy_mae_mm=float(np.abs(w.grip[m] - f[m]).mean() * 1e3),
                             linfit_mae_mm=float(np.abs(w.grip[m] - A @ coef).mean() * 1e3), slope=float(coef[0])))
    # coverage of the clean A policy's closed-loop states
    dv, _ = _nn(X["clean_val"], X["clean_train"])
    tau = float(np.quantile(dv, 0.95))
    st = pool_map(_states, [dict(seed=sd, train_seed=s, policy=str(policy_path(run, "A0", s, 10)))
                            for s in TRAIN_SEEDS for sd in AUDIT_SEEDS], "audit states")
    Q = np.concatenate([c["X"] for r in st for c in r["cans"]])
    qph = _grp(np.concatenate([c["phase"] for r in st for c in r["cans"]]))
    Qn = ((Q - base.mean) / base.std).reshape(len(Q), -1).astype(np.float32)
    for name in ("clean_train", "dart_train"):
        d, _ = _nn(Qn, X[name])
        for G in ["all"] + sorted(set(qph.tolist())):
            m = np.ones(len(Q), bool) if G == "all" else qph == G
            rows.append(dict(measure="coverage", data=name, phase=G, n=int(m.sum()), tau=tau,
                             frac_beyond_tau=float((d[m] > tau).mean()), nn_dist_p50=float(np.median(d[m]))))
    write_rows(run, rows, "audit.csv")
    log(f"audit: tau {tau:.2f}; coverage beyond tau (all): " + ", ".join(
        f"{r['data']} {r['frac_beyond_tau']:.3f}" for r in rows if r["measure"] == "coverage" and r["phase"] == "all"))
    return rows


# --- commands ---------------------------------------------------------------------------------------------
def cmd_run(a):
    global LOG
    from panda_core.learning import bc, obs_ext
    seeds_cfg = l2_obs.check_seeds()
    tr, va, base, sp = l2_obs.data()
    c_norm = obs_ext.ExtNorm.fit(base, "C", tr)
    dev = list(range(DEV[0], DEV[0] + (a.n or DEV[1])))
    cfg = dict(plan="docs/L2_DART_PLAN.md", demo_run=str(DEMO.relative_to(ROOT)), clean_models=str(OBS_RUN.relative_to(ROOT)),
               split=sp, labels=dict(**{k: f"clean {v}" for k, v in CLEAN.items()}, **{k: f"DART {v}" for k, v in DARTC.items()}),
               train_seeds=TRAIN_SEEDS, epochs=EPOCHS, draws_per_epoch=DRAW_N, checkpoints=CKPTS, dev_seeds=[dev[0], dev[-1]],
               final_seeds=list(FINAL), modes=MODES, sampler="F0", lr=1e-3, batch=256, seeds=seeds_cfg,
               noise=dict(seg_s=0.2, sigmas_tried_in_order_mm=[3, 2, 1], rule=">= 80% of cans not truncated"),
               e_norm=[c_norm.e_mean, c_norm.e_std])
    run = create_run("l2_dart", cfg)
    LOG = l2_obs.LOG = run / "log.txt"
    log(f"run dir {run}")
    sigma, ddir, tried = collect(run, sp["train"])
    dtr = obs_ext.attach_features(bc.Windows(ddir, sp["train"]), ddir)
    log(f"sigma {sigma * 1e3:.0f} mm; DART train windows {len(dtr)} (clean {len(tr)})")
    metas = []
    for s in TRAIN_SEEDS:
        for lb, cond in DARTC.items():
            metas.append(train(run, lb, cond, dtr, va, s, base, (c_norm.e_mean, c_norm.e_std)))
        log(f"seed {s}: " + ", ".join(f"{m['label']} val MAE e10 {m['epochs'][-1]['val_grip_mae_mm']:.3f} mm"
                                      for m in metas if m["seed"] == s))
    write_rows(run, [{k: v for k, v in m.items() if k != "epochs"} for m in metas], "models.csv")
    write_rows(run, [dict(label=m["label"], seed=m["seed"], **e) for m in metas for e in m["epochs"]], "training.csv")
    rc = reuse_check(run)
    evals = clean_evals() if rc["differ"] == 0 else []
    labels = list(DARTC) if rc["differ"] == 0 else list(CLEAN) + list(DARTC)
    for mode in MODES:
        log(f"dev evaluation {mode}: {labels}")
        evals += l2_obs.run_pool(tasks(run, labels, dev, CKPTS, (mode,)))
        with open(run / "evals_dev.pkl", "wb") as f:
            pickle.dump([x for x in evals if x["cond"] in DARTC or rc["differ"]], f)
        summarise(run, evals, "dev")
    lg = loop_gain(run)
    au = audit(run, dict(clean_train=tr, clean_val=va, dart_train=dtr), base, ddir)
    write_metrics(run, dict(sigma_mm=sigma * 1e3, sigma_gate=tried, dart_train_windows=len(dtr), clean_train_windows=len(tr),
                            reuse_check=rc, criteria_dev=criteria(run), rollouts_dev_new=len([x for x in evals if x["cond"] in DARTC])))
    log(f"done: {run}")


def cmd_final(a):
    global LOG
    run = Path(a.run)
    LOG = l2_obs.LOG = run / "log.txt"
    if (run / "evals_final.pkl").exists():
        raise SystemExit("final seeds already evaluated (plan: run once)")
    c = criteria(run)
    if not any(v["holds_dev"] for v in c.values()):
        raise SystemExit("criteria 1 and 2 fail on dev: final seeds stay unused (plan)")
    seeds = list(range(FINAL[0], FINAL[0] + FINAL[1]))
    ev = l2_obs.run_pool(tasks(run, list(CLEAN) + list(DARTC), seeds, (EPOCHS,), MODES))
    with open(run / "evals_final.pkl", "wb") as f:
        pickle.dump(ev, f)
    summarise(run, ev, "final")
    m = json.load(open(run / "metrics.json"))
    m.update(criteria=criteria(run), rollouts_final=len(ev))
    write_metrics(run, m)
    log("final done")


def cmd_analyse(a):
    run = Path(a.run)
    summarise(run, clean_evals() + pickle.load(open(run / "evals_dev.pkl", "rb")), "dev")
    print(json.dumps(criteria(run), indent=1, default=str))


def cmd_release(a):
    """Re-score with "sorted and released by the policy" (docs/L2_DART.md, correction)."""
    global LOG
    run = Path(a.run)
    LOG = l2_obs.LOG = run / "log.txt"
    out = []
    for tag, (s0, n) in (("dev", DEV), ("final", FINAL)):
        t = [dict(x, set=tag) for x in tasks(run, list(CLEAN) + list(DARTC), list(range(s0, s0 + n)), (EPOCHS,), MODES)]
        out += pool_map(_release, t, f"release check {tag}")
    rows = [dict(set=x["set"], cond=x["cond"], train_seed=x["train_seed"], epoch=x["epoch"], mode=x["mode"], seed=x["seed"], **c)
            for x in out for c in x["rows"]]
    write_rows(run, rows, "release_check.csv")
    summ = []
    key = lambda r: (r["set"], r["cond"], r["train_seed"], r["mode"])
    for k in sorted({key(r) for r in rows}):
        rr = [r for r in rows if key(r) == k]
        by = {}
        for r in rr:
            by.setdefault(r["seed"], {})[r["can"]] = r
        ok = lambda d, strict: all(d[c]["outcome"] == "sorted" and (d[c]["released"] or not strict) for c in d)
        full = [r for r in rr if r["can"] == "can_full"]
        summ.append(dict(set=k[0], cond=k[1], train_seed=k[2], mode=k[3], n=len(by),
                         both_sorted=float(np.mean([ok(d, False) for d in by.values()])),
                         both_sorted_released=float(np.mean([ok(d, True) for d in by.values()])),
                         full_sorted=float(np.mean([r["outcome"] == "sorted" for r in full])),
                         full_sorted_released=float(np.mean([r["outcome"] == "sorted" and r["released"] for r in full])),
                         full_held_at_retreat_end=float(np.mean([r["reached_retreat"] and not r["released"] for r in full]))))
    write_rows(run, summ, "release_summary.csv")
    release_paired(run)
    log("release check done")


def release_paired(run):
    """McNemar on "both sorted and released by the policy", from release_check.csv."""
    from l2_diag import mcnemar
    ep = {}
    for r in csv.DictReader(open(Path(run) / "release_check.csv")):
        ep.setdefault((r["set"], r["cond"], r["train_seed"], r["mode"]), {}).setdefault(r["seed"], {})[r["can"]] = r
    ok = lambda d: all(d[c]["outcome"] == "sorted" and d[c]["released"] == "True" for c in d)
    out = []
    for (st, a, s, m) in sorted(ep):
        for x, y in PAIRS:
            if a != x or (st, y, s, m) not in ep:
                continue
            A, B = ep[(st, x, s, m)], ep[(st, y, s, m)]
            sd = sorted(set(A) & set(B))
            xa, xb = [ok(A[k]) for k in sd], [ok(B[k]) for k in sd]
            out.append(dict(set=st, a=x, b=y, train_seed=s, mode=m, n=len(sd), a_rate=float(np.mean(xa)),
                            b_rate=float(np.mean(xb)), **mcnemar(xa, xb)))
    write_rows(Path(run), out, "release_paired.csv")
    return out


def main():
    global POOL
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--n", type=int, default=None)
    p = sub.add_parser("final"); p.add_argument("run")
    p = sub.add_parser("analyse"); p.add_argument("run")
    p = sub.add_parser("release"); p.add_argument("run")
    p = sub.add_parser("release-paired"); p.add_argument("run")
    a = ap.parse_args()
    dict(run=cmd_run, final=cmd_final, analyse=cmd_analyse, release=cmd_release,
         **{"release-paired": lambda a: release_paired(a.run)})[a.cmd](a)


if __name__ == "__main__":
    main()
