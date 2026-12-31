"""L2-D (docs/L2_DIAGNOSIS.md): closed-loop diagnosis of the pilot BC checkpoints. No training.

    python scripts/l2_diag.py run     [--n 100]      # R0-R5 rollouts on seeds 11600-11699, analysis, CSV
    python scripts/l2_diag.py analyse DIAG_RUN       # re-run the analysis from the saved results.pkl
    python scripts/l2_diag.py plots   DIAG_RUN       # SVG figures from the saved CSV/JSON
"""
import argparse
import csv
import gzip
import json
import multiprocessing as mp
import pickle
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panda_core.learning import diag  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

POOL = 7
START = 11600
ROOT = Path(__file__).resolve().parents[1]
PILOT_EVAL = ROOT / "runs/2026-12-31_l2_eval_s11600_n100"
TRAIN = {"F0": ROOT / "runs/2026-12-31_l2_train_F0_s42", "F2": ROOT / "runs/2026-12-31_l2_train_F2_s42"}
EPOCHS = (1, 2, 3, 5, 10)
AGENTS = [f"{s}:{e}" for s in TRAIN for e in EPOCHS]
EXAMPLE_SEEDS = range(START, START + 5)
GROUPS = {"TO_PREGRASP": "approach", "OBSERVE_SETTLE": "approach", "TO_ABOVE": "approach", "TARE": "approach",
          "DESCEND": "approach", "CLOSE": "CLOSE", "SETTLE": "SETTLE", "LIFT": "LIFT", "TRIGGER_TIGHTEN": "TRIGGER",
          "TRIGGER_SETTLE": "TRIGGER", "LIFT_SETTLE": "LIFT_SETTLE", "TIGHTEN": "TIGHTEN", "TIGHTEN_SETTLE": "TIGHTEN",
          "TRANSPORT": "TRANSPORT", "PLACE": "PLACE", "PLACE_GUARDED": "PLACE"}
ROW_KEYS = ("can", "outcome_s3", "crushed", "attempts", "f_pad_max_N", "time_s", "final_state")
DT = 0.01
LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def pol_path(agent):
    s, e = agent.split(":")
    return str(Path(TRAIN[s]) / f"policy_e{e}.npz")


# --- worker --------------------------------------------------------------------------------------------
def _crossings(x):
    x = np.asarray(x, bool)
    return int(np.sum(x & ~np.r_[False, x[:-1]]))


def _longest(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def _hist(c, groups_feat):
    f = diag.features(c["obs"], c["cmd"])
    g = np.array([GROUPS.get(p, "other") for p in c["phase"]])
    ok = ~np.isnan(c["obs"][:, 0])
    for grp in set(g):
        m = ok & (g == grp)
        for name, v in f.items():
            groups_feat[(grp, name)] = np.histogram(np.clip(v[m], diag.BINS[name][0], diag.BINS[name][-1]),
                                                    diag.BINS[name])[0]
    return groups_feat


def _trigger_block(c, p_q):
    """Attempt-0 trigger queries of one can with policy probabilities p_q (one per query)."""
    a0 = c["q_att"] == 0
    k = c["q_k"][a0]
    m = c["q_m"][a0]
    shadow = np.nan_to_num(m, nan=-1.0) > diag.M_TH
    p = np.asarray(p_q)[a0]
    t_rel = (k - c["j_lift0"]) * DT if c["j_lift0"] is not None else np.full(len(k), np.nan)
    pos = p > 0.5
    first = int(np.argmax(pos)) if pos.any() else None
    sh_first = int(np.argmax(shadow)) if shadow.any() else None
    return dict(k=k, t_rel=t_rel, m=m, shadow=shadow, p=p,
                max_p=float(p.max()) if len(p) else np.nan, crossings=_crossings(pos),
                first_t=float(t_rel[first]) if (first is not None and c["j_lift0"] is not None) else None,
                shadow_first_t=float(t_rel[sh_first]) if (sh_first is not None and c["j_lift0"] is not None) else None,
                longest_fp=_longest(pos & ~shadow), n=len(p),
                conf=[int(np.sum(~pos & ~shadow)), int(np.sum(pos & ~shadow)), int(np.sum(~pos & shadow)),
                      int(np.sum(pos & shadow))])


def _phase_conf(c, p_all, g_all, ks):
    out = {}
    lab = c["label"][ks]
    ph = c["phase"][ks]
    pos = p_all > 0.5
    err_g = np.abs(g_all - c["cmd"][ks])
    for name in set(ph):
        m = ph == name
        out[name] = dict(conf=[int(np.sum(m & ~pos & ~lab)), int(np.sum(m & pos & ~lab)), int(np.sum(m & ~pos & lab)),
                               int(np.sum(m & pos & lab))], grip_abs_err_sum=float(err_g[m].sum()), n=int(m.sum()))
    return out


def _divergence(c, c0, std, live_fire_k):
    n = min(len(c["phase"]), len(c0["phase"]))
    same = c["phase"][:n] == c0["phase"][:n]
    k_ph = int(np.argmin(same)) if not same.all() else None
    n_al = k_ph if k_ph is not None else n
    dcmd = np.abs(c["cmd"][:n_al] - c0["cmd"][:n_al])
    k_act = int(np.argmax(dcmd > 5e-4)) if (dcmd > 5e-4).any() else None      # first action error > 0.5 mm
    k_any = int(np.argmax(dcmd > 1e-6)) if (dcmd > 1e-6).any() else None      # first action difference
    a, b = c["obs"][:n_al], c0["obs"][:n_al]
    dz = (a - b) / std
    dist = np.sqrt(np.nanmean(dz ** 2, axis=1))
    diff = np.nan_to_num(np.abs(a - b)).max(1) > 1e-5
    k_obs = int(np.argmax(diff)) if diff.any() else None
    curve = np.full(321, np.nan, np.float32)
    if k_act is not None:
        lo, hi = k_act - 20, min(k_act + 301, n_al)
        src = np.arange(max(lo, 0), hi)
        curve[src - lo] = dist[src]
    j0 = c0["j_lift0"]
    return dict(k_act_any=k_any, phase_act_any=str(c["phase"][k_any]) if k_any is not None else None,
                k_act_dev=k_act, phase_act_dev=str(c["phase"][k_act]) if k_act is not None else None,
                t_act_dev_rel=(k_act - j0) * DT if (k_act is not None and j0 is not None) else None,
                k_obs_dev=k_obs, k_phase_div=k_ph,
                cmd_dev_mm_at_lift0=float(dcmd[j0] * 1e3) if (j0 is not None and j0 < n_al) else None,
                dist_at_fire=float(dist[live_fire_k]) if (live_fire_k is not None and live_fire_k < n_al) else None,
                fire_after_act_dev=(live_fire_k > k_act) if (live_fire_k is not None and k_act is not None) else None,
                curve=curve)


def _task(a):
    cond, seed, agent, r0_dir = a
    from panda_core.learning import bc
    t0 = time.perf_counter()
    agents = AGENTS if cond == "R0" else ([agent] if agent else [])
    pols = {ag: bc.NumpyPolicy(bc.load_npz(pol_path(ag))) for ag in agents}
    live = pols[agent] if agent else None
    rows, cans = diag.run(cond, seed, live)
    out = dict(cond=cond, seed=seed, agent=agent or "-", rows=[], cans=[], wall=0.0)
    for r in rows:
        out["rows"].append(dict(cond=cond, agent=agent or "-", seed=seed, **{k: r.get(k) for k in ROW_KEYS}))
    r0 = None
    if cond != "R0" and r0_dir:
        with open(Path(r0_dir) / f"{seed}.pkl", "rb") as f:
            r0 = pickle.load(f)
    # obs distance in train-normalised units (the train split is the same for F0 and F2: one Norm)
    std = np.asarray(bc.load_npz(pol_path(AGENTS[-1]))["std"], np.float32).reshape(-1, diag.FEAT)[-1]
    for i, c in enumerate(cans):
        res = dict(can=c["name"], mass=c["mass"], j_lift0=c["j_lift0"], hist=_hist(c, {}))
        tac = diag.features(c["obs"], c["cmd"])["tactile_N"]
        over = np.nan_to_num(tac) > 20.0                 # pad force magnitude (noisy tactile3) above F_crush
        k20 = int(np.argmax(over)) if over.any() else None
        res["k_tac20"], res["phase_tac20"] = k20, (str(c["phase"][k20]) if k20 is not None else None)
        res["t_tac20_rel"] = (k20 - c["j_lift0"]) * DT if (k20 is not None and c["j_lift0"] is not None) else None
        ks, X = diag.windows(c["obs"])
        kpos = {int(k): j for j, k in enumerate(ks)}
        exp_fire = c["q_fire"] if diag.COND[cond]["trig"] == "expert" else None
        live_fire = c["q_fire"][c["q_att"] == 0] if diag.COND[cond]["trig"].startswith("bc") else None
        res["fire_attempt0"] = bool(c["q_fire"][c["q_att"] == 0].any())
        res["fire_any"] = bool(c["q_fire"].any())
        res["expert_fire"] = None if exp_fire is None else bool(exp_fire[c["q_att"] == 0].any())
        res["trig"], res["phase"] = {}, {}
        for ag, pol in pols.items():
            g_all, p_all = diag.forward(pol, X) if len(X) else (np.zeros(0), np.zeros(0))
            # the policy's p at each query: the window ending at the query's reading
            p_q = np.array([p_all[kpos[k]] if k in kpos else np.nan for k in c["q_k"]])
            if cond in ("R2", "R3", "R3x") and len(p_q):
                assert np.allclose(p_q[~np.isnan(c["q_p"])], c["q_p"][~np.isnan(c["q_p"])], atol=1e-5)
            res["trig"][ag] = _trigger_block(c, p_q)
            on = p_all > 0.5                              # first step, any phase, where p > 0.5
            res.setdefault("p_on", {})[ag] = (str(c["phase"][ks[int(np.argmax(on))]]),
                                              int(ks[int(np.argmax(on))])) if on.any() else (None, None)
            if cond in ("R0", "R1"):           # labels from the expert's own trigger
                res["phase"][ag] = _phase_conf(c, p_all, g_all, ks)
            if seed in EXAMPLE_SEEDS:
                res.setdefault("traj_p", {})[ag] = (ks, p_all.astype(np.float32), g_all.astype(np.float32))
        res["expert_trig"] = _trigger_block(c, np.where(c["q_fire"], 1.0, 0.0)) if exp_fire is not None else None
        if r0 is not None:
            lk = None
            if live_fire is not None and live_fire.any():
                lk = int(c["q_k"][c["q_att"] == 0][int(np.argmax(live_fire))])
            res["div"] = _divergence(c, r0[i], std, lk)
        if seed in EXAMPLE_SEEDS:
            f = diag.features(c["obs"], c["cmd"])
            res["traj"] = dict(phase=c["phase"], **{k: v.astype(np.float32) for k, v in f.items()})
        out["cans"].append(res)
    if cond == "R0":
        with open(Path(r0_dir) / f"{seed}.pkl", "wb") as f:
            pickle.dump([dict(phase=c["phase"], cmd=c["cmd"], obs=c["obs"], j_lift0=c["j_lift0"]) for c in cans], f)
    out["wall"] = time.perf_counter() - t0
    return out


# --- pool with heartbeat and stall guard ------------------------------------------------------------------
def run_pool(tasks, beat_s=30, stall_s=600):
    t0 = last_done = last_beat = time.time()
    done = 0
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
            if time.time() - last_beat >= beat_s or done == len(tasks):
                el = time.time() - t0
                log(f"progress: {done}/{len(tasks)} ({r['cond']} {r['agent']} {r['seed']}, {r['wall']:.1f} s), "
                    f"elapsed {el:.0f} s, eta {el / done * (len(tasks) - done):.0f} s")
                last_beat = time.time()
            yield r


# --- analysis ----------------------------------------------------------------------------------------------
def mcnemar(a, b):
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    return dict(a_only=n10, b_only=n01, p=p)


def _q(h, edges, qs=(0.1, 0.5, 0.9)):
    if h.sum() == 0:
        return [None] * len(qs)
    c = np.cumsum(h) / h.sum()
    mid = (edges[:-1] + edges[1:]) / 2
    return [float(mid[np.searchsorted(c, q)]) for q in qs]


def _w1(h1, h2, edges):
    if h1.sum() == 0 or h2.sum() == 0:
        return None
    return float(np.sum(np.abs(np.cumsum(h1) / h1.sum() - np.cumsum(h2) / h2.sum()) * np.diff(edges)))


def _rate(a, b):
    return None if b == 0 else a / b


def analyse(run, results):
    keyname = lambda r: (r["cond"], r["agent"])
    rows = [x for r in results for x in r["rows"]]
    write_rows(run, rows, "episodes.csv")
    by = {}
    for r in rows:
        by.setdefault(keyname(r), {})[(r["seed"], r["can"])] = r
    # 4. task level
    task = []
    for (cond, ag), d in sorted(by.items()):
        f = [r for (s, c), r in d.items() if c == "can_full"]
        e = [r for (s, c), r in d.items() if c == "can_empty"]
        seeds = sorted({s for s, _ in d})
        hs = sum(r["outcome_s3"] == "sorted" for r in f) / len(f)
        es = sum(r["outcome_s3"] == "sorted" for r in e) / len(e)
        both = sum(d[(s, "can_full")]["outcome_s3"] == "sorted" and d[(s, "can_empty")]["outcome_s3"] == "sorted"
                   for s in seeds) / len(seeds)
        task.append(dict(cond=cond, agent=ag, n_seeds=len(seeds), heavy_success=hs, empty_success=es,
                         balanced_success=(hs + es) / 2, both_success=both,
                         empty_crush_rate=sum(r["crushed"] for r in e) / len(e),
                         heavy_drop_rate=sum(r["outcome_s3"] == "floor" for r in f) / len(f),
                         empty_drop_rate=sum(r["outcome_s3"] == "floor" for r in e) / len(e),
                         heavy_peak_N_median=float(np.median([r["f_pad_max_N"] for r in f])),
                         empty_peak_N_median=float(np.median([r["f_pad_max_N"] for r in e])),
                         time_s_median=float(np.median([r["time_s"] for r in f + e])),
                         heavy_retry_rate=sum(int(r["attempts"]) > 1 for r in f) / len(f),
                         empty_retry_rate=sum(int(r["attempts"]) > 1 for r in e) / len(e)))
    write_rows(run, task, "task_summary.csv")
    # paired comparisons, same seeds
    pairs = []
    ok = lambda d, s, c: d[(s, c)]["outcome_s3"] == "sorted"
    for ag in AGENTS:
        for a_, b_ in (("R1", "R0"), ("R2", "R0"), ("R3", "R0"), ("R3", "R1"), ("R3", "R2"), ("R3x", "R3"),
                       ("R3x", "R1"), ("R3x", "R2")):
            A = by[(a_, ag)]
            B = by[(b_, "-")] if b_ == "R0" else by[(b_, ag)]
            seeds = sorted({s for s, _ in A} & {s for s, _ in B})
            for can in ("can_full", "can_empty"):
                pairs.append(dict(agent=ag, a=a_, b=b_, can=can, n=len(seeds),
                                  **mcnemar([ok(A, s, can) for s in seeds], [ok(B, s, can) for s in seeds])))
    write_rows(run, pairs, "paired.csv")
    # 2. trigger diagnosis
    trig, phase_rows, qrows = [], [], []
    hist_p = {}
    agg = {}
    for r in results:
        for c in r["cans"]:
            blocks = dict(c["trig"])
            if c["expert_trig"] is not None:
                blocks["expert_rule"] = c["expert_trig"]
            for ag, b in blocks.items():
                key = (r["cond"], r["agent"], ag, c["can"])
                A = agg.setdefault(key, dict(n_cans=0, fire_a0=0, conf=np.zeros(4, int), max_p=[], crossings=[],
                                             first_t=[], longest_fp=[], onset_err=[], early=0, any_cross=0))
                A["n_cans"] += 1
                live = (ag == r["agent"] and r["cond"] in ("R2", "R3", "R3x")) or (ag == "expert_rule")
                A["fire_a0"] += int(c["fire_attempt0"]) if live else int(b["crossings"] > 0)
                A["conf"] += b["conf"]
                A["max_p"].append(b["max_p"])
                A["crossings"].append(b["crossings"])
                A["any_cross"] += int(b["crossings"] > 0)
                A["longest_fp"].append(b["longest_fp"])
                if b["first_t"] is not None:
                    A["first_t"].append(b["first_t"])
                if c["can"] == "can_full" and b["first_t"] is not None and b["shadow_first_t"] is not None:
                    A["onset_err"].append(b["first_t"] - b["shadow_first_t"])
                if c["can"] == "can_full" and b["first_t"] is not None and \
                        (b["shadow_first_t"] is None or b["first_t"] < b["shadow_first_t"]):
                    A["early"] += 1
                if ag != "expert_rule":
                    h = hist_p.setdefault(key, np.zeros(20, int))
                    h += np.histogram(b["p"][~np.isnan(b["p"])], np.linspace(0, 1, 21))[0]
                    if ag == r["agent"] or r["cond"] == "R0":
                        for j in range(len(b["k"])):
                            qrows.append((r["cond"], r["agent"], ag, r["seed"], c["can"], int(b["k"][j]),
                                          round(float(b["t_rel"][j]), 2), round(float(b["m"][j]), 4),
                                          int(b["shadow"][j]), round(float(b["p"][j]), 4)))
            for ag, ph in c.get("phase", {}).items():
                for name, v in ph.items():
                    P = agg.setdefault(("phase", r["cond"], ag, c["can"], name),
                                       dict(conf=np.zeros(4, int), g=0.0, n=0))
                    P["conf"] += v["conf"]
                    P["g"] += v["grip_abs_err_sum"]
                    P["n"] += v["n"]
    for key, A in agg.items():
        if key[0] == "phase":
            continue
        cond, run_ag, ag, can = key
        tn, fp, fn, tp = A["conf"]
        trig.append(dict(cond=cond, live_agent=run_ag, model=ag, can=can, n_cans=A["n_cans"],
                         can_trigger_rate=A["fire_a0"] / A["n_cans"],
                         episodes_with_crossing=A["any_cross"] / A["n_cans"],
                         tick_tn=tn, tick_fp=fp, tick_fn=fn, tick_tp=tp,
                         tick_precision=_rate(tp, tp + fp), tick_recall=_rate(tp, tp + fn), tick_fpr=_rate(fp, fp + tn),
                         max_p_median=float(np.nanmedian(A["max_p"])) if A["max_p"] else None,
                         crossings_mean=float(np.mean(A["crossings"])),
                         first_cross_t_median=float(np.median(A["first_t"])) if A["first_t"] else None,
                         longest_fp_steps_median=float(np.median(A["longest_fp"])),
                         longest_fp_steps_max=int(np.max(A["longest_fp"])),
                         early_trigger_full=A["early"] if can == "can_full" else None,
                         onset_abs_err_s_median=float(np.median(np.abs(A["onset_err"]))) if A["onset_err"] else None,
                         onset_err_s_median=float(np.median(A["onset_err"])) if A["onset_err"] else None,
                         onset_n=len(A["onset_err"])))
    trig.sort(key=lambda x: (x["cond"], x["live_agent"], x["model"], x["can"]))
    write_rows(run, trig, "trigger_summary.csv")
    for key, P in agg.items():
        if key[0] != "phase":
            continue
        _, cond, ag, can, name = key
        tn, fp, fn, tp = P["conf"]
        phase_rows.append(dict(cond=cond, model=ag, can=can, phase=name, n=P["n"], tn=tn, fp=fp, fn=fn, tp=tp,
                               error_rate=(fp + fn) / max(P["n"], 1), fpr=_rate(fp, fp + tn), fnr=_rate(fn, fn + tp),
                               # only on R0 states: in R1 the command is the policy's own grip
                               grip_mae_mm=P["g"] / max(P["n"], 1) * 1e3 if cond == "R0" else None))
    phase_rows.sort(key=lambda x: (x["cond"], x["model"], x["can"], x["phase"]))
    write_rows(run, phase_rows, "phase_errors.csv")
    with open(run / "p_hist.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "live_agent", "model", "can"] + [f"p{b / 20:.2f}" for b in range(20)])
        for k, h in sorted(hist_p.items()):
            w.writerow(list(k) + h.tolist())
    with gzip.open(run / "trigger_queries.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "live_agent", "model", "seed", "can", "k", "t_rel_s", "load_kg", "expert_decision", "p"])
        w.writerows(qrows)
    # 3. distribution shift
    H = {}
    for r in results:
        for c in r["cans"]:
            for (grp, feat), h in c["hist"].items():
                k = (r["cond"], r["agent"], c["can"], grp, feat)
                H[k] = H.get(k, 0) + h
    shift = []
    for (cond, ag, can, grp, feat), h in sorted(H.items()):
        ref = H.get(("R0", "-", can, grp, feat))
        e = diag.BINS[feat]
        mid = (e[:-1] + e[1:]) / 2
        q = _q(h, e)
        shift.append(dict(cond=cond, agent=ag, can=can, phase=grp, feature=feat, n=int(h.sum()),
                          mean=float((h * mid).sum() / h.sum()) if h.sum() else None, p10=q[0], p50=q[1], p90=q[2],
                          w1_vs_R0=_w1(h, ref, e) if ref is not None else None))
    write_rows(run, shift, "shift.csv")
    div, curves = [], {}
    for r in results:
        for c in r["cans"]:
            d = c.get("div")
            if d is None:                                 # R0: the reference itself (onsets only)
                d = dict(curve=None)
            po = c.get("p_on", {}).get(r["agent"], (None, None))
            j0 = c["j_lift0"]
            div.append(dict(cond=r["cond"], agent=r["agent"], seed=r["seed"], can=c["can"],
                            **{k: v for k, v in d.items() if k != "curve"},
                            k_tac20=c["k_tac20"], phase_tac20=c["phase_tac20"], t_tac20_rel=c["t_tac20_rel"],
                            k_p_on=po[1], phase_p_on=po[0],
                            t_p_on_rel=(po[1] - j0) * DT if (po[1] is not None and j0 is not None) else None,
                            fire_attempt0=c["fire_attempt0"]))
            if d["curve"] is not None:
                curves.setdefault((r["cond"], r["agent"], c["can"]), []).append(d["curve"])
    write_rows(run, div, "divergence.csv")
    with open(run / "divergence_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "agent", "can", "n"] + [str(o) for o in range(-20, 301)])
        for k, cv in sorted(curves.items()):
            a = np.array(cv)
            n = np.sum(~np.isnan(a), 0)
            m = np.where(n > 0, np.nansum(a, 0) / np.maximum(n, 1), np.nan)
            w.writerow(list(k) + [int(n.min())] + [f"{x:.4f}" if not np.isnan(x) else "" for x in m])
    # example trajectories (seeds 11600-11604, every 2nd step)
    with gzip.open(run / "examples.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "agent", "seed", "can", "k", "t_rel_s", "phase", "tactile_N", "tau_norm_Nm", "finger_m",
                    "grip_cmd_m"] + [f"p[{a}]" for a in AGENTS])
        for r in results:
            for c in r["cans"]:
                if "traj" not in c or (r["agent"] not in ("-", "F0:10", "F2:10", "F0:2", "F2:2")):
                    continue
                t = c["traj"]
                j0 = c["j_lift0"]
                pk = {}
                for ag, (ks, p, g) in c.get("traj_p", {}).items():
                    pk[ag] = dict(zip(ks.tolist(), p.tolist()))
                for k in range(0, len(t["phase"]), 2):
                    w.writerow([r["cond"], r["agent"], r["seed"], c["can"], k,
                                round((k - j0) * DT, 2) if j0 is not None else "", t["phase"][k],
                                *[("" if np.isnan(t[x][k]) else round(float(t[x][k]), 5))
                                  for x in ("tactile_N", "tau_norm_Nm", "finger_m", "grip_cmd_m")],
                                *[("" if k not in pk.get(a, {}) else round(pk[a][k], 4)) for a in AGENTS]])
    return dict(task=task, trig=trig)


# --- commands --------------------------------------------------------------------------------------------
def cmd_run(a):
    global LOG
    seeds = list(range(START, START + a.n))
    cfg = dict(seeds=[seeds[0], seeds[-1]], mu=diag.MU, conditions=diag.COND, agents=AGENTS,
               policies={ag: str(Path(pol_path(ag)).relative_to(ROOT)) for ag in AGENTS}, threshold=0.5, expert_load_threshold_kg=diag.M_TH,
               pilot_eval=str(PILOT_EVAL.relative_to(ROOT)), test_split_used=False, new_training=False,
               note="checkpoints, threshold, model and data unchanged; diagnosis only")
    run = create_run(f"l2_diag_s{START}_n{a.n}", cfg)
    LOG = run / "log.txt"
    r0_dir = run / "r0_traces"
    r0_dir.mkdir()
    log(f"run dir {run}")
    t0 = time.time()
    results = []
    tasks = [("R0", s, None, str(r0_dir)) for s in seeds]
    log(f"stage 1: R0 on {len(tasks)} seeds (offline p for all {len(AGENTS)} checkpoints)")
    results += list(run_pool(tasks))
    tasks = [(c, s, ag, str(r0_dir)) for c in diag.BC_CONDS for ag in AGENTS for s in seeds]
    tasks += [(c, s, None, str(r0_dir)) for c in ("R4", "R5") for s in seeds]
    log(f"stage 2: {len(tasks)} rollouts (R1, R2, R3, R3x x {len(AGENTS)} checkpoints; R4, R5)")
    results += list(run_pool(tasks))
    with open(run / "results.pkl", "wb") as f:       # local only (large); the CSVs are the record
        pickle.dump(results, f)
    log(f"rollouts done in {time.time() - t0:.0f} s; analysing")
    gates = gate_pilot(results)
    log(f"gate R3 = pilot rows: {gates}")
    out = analyse(run, results)
    write_metrics(run, dict(wall_s=time.time() - t0, n_rollouts=len(results), gate_R3_equals_pilot=gates))
    log(f"done: {run}")


def gate_pilot(results):
    ref = {(int(r["seed"]), r["can"], r["agent"]): r for r in csv.DictReader(open(Path(PILOT_EVAL) / "raw.csv"))}
    n = bad = 0
    for r in results:
        if r["cond"] != "R3":
            continue
        s, e = r["agent"].split(":")
        for x in r["rows"]:
            p = ref[(x["seed"], x["can"], f"{Path(TRAIN[s]).name}:{e}")]
            n += 1
            bad += any(str(x[k]) != p[k] for k in ("outcome_s3", "attempts", "f_pad_max_N", "time_s"))
    return dict(compared=n, mismatched=bad)


def cmd_analyse(a):
    global LOG
    run = Path(a.run)
    LOG = run / "log.txt"
    results = pickle.load(open(run / "results.pkl", "rb"))
    log("re-analysing saved results")
    analyse(run, results)
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse", "plots"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "analyse":
        cmd_analyse(a)
    else:
        from l2_diag_plots import main as plots   # scripts/l2_diag_plots.py
        plots(Path(a.run))
