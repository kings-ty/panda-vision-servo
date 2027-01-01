"""L2-D2 (docs/L2_GRIP_FAILURE_ANALYSIS.md): why the BC grip head fails. No training, no test split.

    python scripts/l2_grip.py run      [--n 100]    # rollouts (R0 log, handovers, offsets) + analysis
    python scripts/l2_grip.py analyse  RUN          # re-run the analysis from RUN/results.pkl
    python scripts/l2_grip.py plots    RUN          # SVG figures from RUN's CSV files
"""
import argparse
import csv
import gzip
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import warnings

warnings.filterwarnings("ignore", "Mean of empty slice")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from panda_core.learning import diag  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402
from l2_diag import AGENTS, EPOCHS, TRAIN, mcnemar, pol_path  # noqa: E402

POOL = 7
START = 11600
ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "runs/2026-12-31_l2_demos_s11000_n20"
L2D = ROOT / "runs/2026-12-31_l2_diag_s11600_n100"
HANDOVERS = ("DESCEND", "CLOSE", "SETTLE", "LIFT_SETTLE")
DELTAS_MM = (-4.0, -2.0, -1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
SPEC_DELTAS_MM = (-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0)       # the spec's grid; +-2, +-4 added
EXAMPLE_SEEDS = range(START, START + 3)
EXAMPLE_AGENTS = ("F0:2", "F0:10", "F2:2", "F2:10")
GRP = {"TO_PREGRASP": "approach", "OBSERVE_SETTLE": "approach", "TO_ABOVE": "approach", "TARE": "approach",
       "DESCEND": "DESCEND", "CLOSE": "CLOSE", "SETTLE": "SETTLE", "LIFT": "LIFT", "TRIGGER_TIGHTEN": "TRIGGER",
       "TRIGGER_SETTLE": "TRIGGER", "LIFT_SETTLE": "LIFT_SETTLE", "TIGHTEN": "TIGHTEN", "TIGHTEN_SETTLE": "TIGHTEN",
       "TRANSPORT": "TRANSPORT", "PLACE": "PLACE", "PLACE_GUARDED": "PLACE", "RELEASE": "release",
       "RETREAT": "release", "RECOVER_OPEN": "recover", "RECOVER_UP": "recover", "RECOVER_PREGRASP": "recover"}
GROUP_ORDER = ("approach", "DESCEND", "CLOSE", "SETTLE", "LIFT", "TRIGGER", "LIFT_SETTLE", "TIGHTEN", "TRANSPORT",
               "PLACE", "release", "recover")
CANS = ("can_empty", "can_full")         # scene order: can index 0 is the empty can, 1 the full can
TOL_MM = 0.5                             # over-/under-gripping: |BC - expert| above this, mm
F_DIFF_N = 1.0                           # first contact force difference, N
OBS_DIV = 1.0                            # first observation divergence: RMS distance in train std units
P_DIV = 0.1                              # first trigger-probability divergence
KP = 1400.0                              # N/m, the grip servo (STRONG)
DT = 0.01
ROW_KEYS = ("can", "outcome_s3", "crushed", "attempts", "f_pad_max_N", "time_s", "final_state")
LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def grp(phases):
    return np.array([GRP.get(str(p), "other") for p in phases])


def load_pol(agent):
    from panda_core.learning import bc
    return bc.NumpyPolicy(bc.load_npz(pol_path(agent)))


def obs_std():
    from panda_core.learning import bc
    return np.asarray(bc.load_npz(pol_path(AGENTS[-1]))["std"], np.float32).reshape(-1, diag.FEAT)[-1]


# --- error statistics -----------------------------------------------------------------------------------
STAT = ("n", "sum_abs", "sum_sq", "sum_signed", "max_abs", "n_over", "n_under")


def err_acc(acc, key, e_mm):
    """e_mm = BC - expert target (mm); a smaller target is a tighter grip, so e < -TOL is over-gripping."""
    if len(e_mm) == 0:
        return
    a = acc.setdefault(key, np.zeros(len(STAT)))
    a += [len(e_mm), np.abs(e_mm).sum(), (e_mm ** 2).sum(), e_mm.sum(), 0, (e_mm < -TOL_MM).sum(), (e_mm > TOL_MM).sum()]
    a[4] = max(a[4], float(np.abs(e_mm).max()))


def err_rows(acc, **tag):
    out = []
    for key, a in sorted(acc.items()):
        n = a[0]
        out.append(dict(**tag, **dict(zip(("phase", "can"), key)), n=int(n), mae_mm=a[1] / n, rmse_mm=np.sqrt(a[2] / n),
                        signed_mm=a[3] / n, max_abs_mm=a[4], over_frac=a[5] / n, under_frac=a[6] / n))
    return out


def merge(dst, src):
    for k, v in src.items():
        if k in dst:
            m = max(dst[k][4], v[4])
            dst[k] = dst[k] + v
            dst[k][4] = m
        else:
            dst[k] = v.copy()


# --- worker -------------------------------------------------------------------------------------------
def _first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def _ph(c, k):
    return None if k is None else str(c["phase"][k])


def _task(a):
    kind, seed, agent, param, r0_dir = a
    from panda_core.learning import grip_diag as gd
    t0 = time.perf_counter()
    pol = load_pol(agent) if agent else None
    if kind == "R0":
        rows, cans = gd.run(seed, None)
    elif kind == "HO":
        handover, trig = param
        rows, cans = gd.run(seed, pol, handover=handover, trig=trig)
    else:
        rows, cans = gd.run(seed, None, delta=param * 1e-3)
    label = "R0" if kind == "R0" else (f"HO:{param[0]}:{param[1]}" if kind == "HO" else f"D:{param:+.2f}")
    out = dict(kind=kind, cond=label, seed=seed, agent=agent or "-", rows=[], cans=[], err={}, wall=0.0)
    for r in rows:
        out["rows"].append(dict(cond=label, agent=agent or "-", seed=seed, **{k: r.get(k) for k in ROW_KEYS}))
    std = obs_std()
    if kind == "R0":
        with open(Path(r0_dir) / f"{seed}.pkl", "wb") as f:
            pickle.dump([dict(phase=c["phase"], cmd=c["cmd"], obs=c["obs"], pad=c["pad"], plan=c["plan"],
                              attempt=c["attempt"], j_lift0=c["j_lift0"]) for c in cans], f)
        r0 = None
    else:
        with open(Path(r0_dir) / f"{seed}.pkl", "rb") as f:
            r0 = pickle.load(f)
    for i, c in enumerate(cans):
        g = grp(c["phase"])
        res = dict(can=c["name"], j_lift0=c["j_lift0"])
        cont = c["pad"] > 0.5
        # phase-wise pad force (evaluation) for the offset sweep and the force-vs-error figure
        res["pad_by_group"] = {G: (float(c["pad"][g == G].mean()), float(c["pad"][g == G].max()))
                               for G in set(g.tolist())}
        if kind == "HO":
            on = c["bc_on"] & ~np.isnan(c["plan"])
            e = (c["cmd"] - c["plan"]) * 1e3
            for G in set(g[on].tolist()):
                err_acc(out["err"], (G, c["name"]), e[on & (g == G)].astype(np.float64))
            # live act = offline forward on the logged window (timing gate)
            ks, X = diag.windows(c["obs"])
            if len(X):
                g_off, p_off = diag.forward(pol, X)
                ok = ~np.isnan(c["act"][ks, 0])
                assert np.allclose(g_off[ok], np.clip(c["act"][ks, 0][ok], 0, 0.04), atol=1e-6)
                assert np.allclose(p_off[ok], c["act"][ks, 1][ok], atol=1e-5)
                sent = on[ks]
                assert np.allclose(c["cmd"][ks][sent], g_off[sent], atol=1e-6)
            over = np.where(on & cont, -e, -np.inf)          # tighter than the expert while touching, mm
            res["max_overgrip_contact_mm"] = float(over.max()) if np.isfinite(over.max()) else None
            res["max_abs_err_mm"] = float(np.nanmax(np.abs(np.where(on, e, 0.0))))
        # first-error localisation against R0 on the same seed (the same reset and noise schedule)
        if r0 is not None:
            c0 = r0[i]
            n = min(len(c["phase"]), len(c0["phase"]))
            same_ph = (c["phase"][:n] == c0["phase"][:n]) & (c["attempt"][:n] == c0["attempt"][:n])
            n_al = _first(~same_ph) if not same_ph.all() else n
            dcmd = np.abs(c["cmd"][:n_al] - c0["cmd"][:n_al]) * 1e3
            dpad = np.abs(c["pad"][:n_al] - c0["pad"][:n_al])
            a_, b_ = c["obs"][:n_al], c0["obs"][:n_al]
            dist = np.sqrt(np.nanmean(((a_ - b_) / std) ** 2, axis=1))
            anydiff = np.nan_to_num(np.abs(a_ - b_)).max(1) > 1e-5 if n_al else np.zeros(0, bool)
            ev = dict(k_act_any=_first(dcmd > 1e-3), k_act_05=_first(dcmd > 0.5), k_act_1=_first(dcmd > 1.0),
                      k_act_2=_first(dcmd > 2.0), k_force=_first(dpad > F_DIFF_N), k_obs_any=_first(anydiff),
                      k_obs_div=_first(np.nan_to_num(dist) > OBS_DIV), k_phase_div=n_al if n_al < n else None)
            if pol is not None:
                ks0, X0 = diag.windows(c0["obs"][:n_al])
                if len(X0):
                    _, p0 = diag.forward(pol, X0)
                    pl = c["act"][ks0, 1]
                    ev["k_p_div"] = int(ks0[_first(np.abs(pl - p0) > P_DIV)]) if (np.abs(pl - p0) > P_DIV).any() else None
                else:
                    ev["k_p_div"] = None
            ev["k_pad20"] = _first(c["pad"] > 20.0)
            ev["k_attempt"] = _first(c["attempt"] > 0)
            if kind == "HO":
                kh = _first(c["bc_on"])
                ev["k_handover"] = kh
                if kh is not None and kh > 0 and i == 0:   # before the handover the rollout is R0's (first can:
                    # the second can starts where the first can's rollout left the arm, so only can 0 shares R0's state)
                    m = min(kh, n_al)
                    res["pre_handover_obs_equal"] = bool(np.array_equal(np.nan_to_num(c["obs"][:m]),
                                                                        np.nan_to_num(c0["obs"][:m])))
                # the policy's error against the expert's planned grip, first threshold crossings
                e_abs = np.where(c["bc_on"] & ~np.isnan(c["plan"]), np.abs(c["cmd"] - np.where(np.isnan(c["plan"]), c["cmd"], c["plan"])) * 1e3, 0.0)
                for th in (0.5, 1.0, 2.0):
                    ev[f"k_err_{th}"] = _first(e_abs > th)
                ev["finger_dev_mm_at_lift0"] = (float((c["obs"][c0["j_lift0"], 7] - c0["obs"][c0["j_lift0"], 7]) * 1e3)
                                                if (c0["j_lift0"] is not None and c0["j_lift0"] < n_al) else None)
            res["ev"] = ev
            res["ev_phase"] = {k: _ph(c, v) for k, v in ev.items() if k.startswith("k_")}
        if seed in EXAMPLE_SEEDS and (agent in EXAMPLE_AGENTS or kind != "HO"):
            res["traj"] = dict(phase=c["phase"][::2], cmd=c["cmd"][::2], plan=c["plan"][::2], pad=c["pad"][::2],
                               finger=c["obs"][::2, 7])
        out["cans"].append(res)
    out["wall"] = time.perf_counter() - t0
    return out


# --- pool with heartbeat and stall guard (as scripts/l2_diag.py) ----------------------------------------------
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


# --- offline analyses (demonstrations, open loop, loop gain) -----------------------------------------------------
def demo_split():
    from panda_core.learning import bc
    import yaml
    cfg = yaml.safe_load(open(TRAIN["F0"] / "config.yaml"))
    seeds = sorted(int(p.stem) for p in (DEMO / "episodes").glob("*.npz"))
    sp = bc.split_seeds(seeds)
    assert sp["train"] == cfg["train_seeds"] and sp["val"] == cfg["val_seeds"]
    return sp


def demo_cans(seeds):
    from panda_core.learning import bc
    out = []
    for s in seeds:
        for i, c in enumerate(bc.load_episode(DEMO / "episodes" / f"{s}.npz")):
            out.append(dict(seed=s, can=CANS[i], **c))
    return out


def expert_distribution(run, cans):
    """Phase-wise statistics of the expert's finger target on the train split."""
    rows, rel = [], []
    acc = {}
    for c in cans:
        g = grp(c["phase"])
        a = c["grip"] * 1e3
        d = np.r_[np.nan, np.diff(a)]
        tac = np.linalg.norm(c["obs_pre"][:, 15:21].reshape(-1, 2, 3), axis=2).sum(1)
        for G in set(g.tolist()):
            m = g == G
            A = acc.setdefault((G, c["can"]), dict(a=[], d=[], tac=[], obs=[], prev=[]))
            A["a"].append(a[m]); A["d"].append(d[m]); A["tac"].append(tac[m])
            A["obs"].append(c["obs_pre"][m]); A["prev"].append(np.r_[np.nan, a[:-1]][m])
    for G in GROUP_ORDER:
        for can in CANS:
            if (G, can) not in acc:
                continue
            A = {k: np.concatenate(v) for k, v in acc[(G, can)].items()}
            a, d, tac = A["a"], A["d"], A["tac"]
            dd = d[~np.isnan(d)]
            ok = ~np.isnan(A["obs"]).any(1) & ~np.isnan(A["prev"])
            r2 = lambda X, y: _r2(X[ok], y[ok])
            rows.append(dict(phase=G, can=can, n=len(a), grip_mean_mm=a.mean(), grip_std_mm=a.std(), grip_min_mm=a.min(),
                             grip_p10_mm=np.percentile(a, 10), grip_p50_mm=np.percentile(a, 50),
                             grip_p90_mm=np.percentile(a, 90), grip_max_mm=a.max(),
                             delta_mean_mm=dd.mean() if len(dd) else None, delta_std_mm=dd.std() if len(dd) else None,
                             delta_min_mm=dd.min() if len(dd) else None, delta_max_mm=dd.max() if len(dd) else None,
                             change_frac=float((np.abs(dd) > 1e-4).mean()) if len(dd) else None,
                             step_frac=float((np.abs(dd) > 0.5).mean()) if len(dd) else None,
                             tactile_p10_N=np.nanpercentile(tac, 10), tactile_p50_N=np.nanpercentile(tac, 50),
                             tactile_p90_N=np.nanpercentile(tac, 90), tactile_max_N=np.nanmax(tac),
                             r2_finger=r2(A["obs"][:, 7:8], a), r2_obs=r2(A["obs"], a),
                             r2_prev_action=r2(A["prev"][:, None], a)))
    write_rows(run, rows, "expert_actions.csv")
    return rows


def _r2(X, y):
    if len(y) < 10 or y.std() < 1e-9:
        return None
    X1 = np.c_[X, np.ones(len(X))]
    w, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return float(1 - np.var(y - X1 @ w) / np.var(y))


def nn_analysis(run, cans, pol, k_nn=10):
    """Cross-episode nearest neighbours in the policy's input space (normalised windows), train split."""
    X, A, ep, ph, can, kk = [], [], [], [], [], []
    for c in cans:
        ks, W = diag.windows(c["obs_pre"])
        X.append(((W - pol.norm.mean) / pol.norm.std).reshape(len(W), -1))
        A.append(c["grip"][ks] * 1e3); ep.append(np.full(len(ks), c["seed"])); ph.append(grp(c["phase"][ks]))
        can.append(np.full(len(ks), c["can"])); kk.append(ks)
    X = np.concatenate(X).astype(np.float32)
    A, ep, ph, can, kk = map(np.concatenate, (A, ep, ph, can, kk))
    n, D = X.shape
    sq = (X ** 2).sum(1)
    nn_i = np.zeros((n, k_nn), int)
    nn_d = np.zeros((n, k_nn), np.float32)
    for b in range(0, n, 1024):
        j = slice(b, min(b + 1024, n))
        d2 = sq[j, None] + sq[None] - 2 * X[j] @ X.T
        d2[ep[j, None] == ep[None]] = np.inf              # other episodes only (no adjacent-tick matches)
        idx = np.argpartition(d2, k_nn, axis=1)[:, :k_nn]
        dd = np.take_along_axis(d2, idx, 1)
        o = np.argsort(dd, 1)
        nn_i[j], nn_d[j] = np.take_along_axis(idx, o, 1), np.sqrt(np.maximum(np.take_along_axis(dd, o, 1), 0) / D)
    da = np.abs(A[nn_i[:, 0]] - A)                       # 1-NN action difference, mm
    fing = X.reshape(n, -1, diag.FEAT)[:, -1, 7] * pol.norm.std[7]    # last finger reading (m, centred)
    dfing = np.abs(fing[nn_i[:, 0]] - fing) * 1e3         # 1-NN finger-reading difference, mm
    spread = A[nn_i].max(1) - A[nn_i].min(1)              # range of the 10 neighbours' actions, mm
    rows = []
    for G in GROUP_ORDER:
        for cn in CANS:
            m = (ph == G) & (can == cn)
            if not m.any():
                continue
            rows.append(dict(phase=G, can=cn, n=int(m.sum()), nn_dist_p50=float(np.median(nn_d[m, 0])),
                             nn_da_mae_mm=float(da[m].mean()), nn_da_p90_mm=float(np.percentile(da[m], 90)),
                             nn_da_max_mm=float(da[m].max()), nn_da_gt1_frac=float((da[m] > 1).mean()),
                             nn_da_gt5_frac=float((da[m] > 5).mean()),
                             knn_spread_p50_mm=float(np.median(spread[m])), knn_spread_p90_mm=float(np.percentile(spread[m], 90)),
                             knn_spread_gt5_frac=float((spread[m] > 5).mean()),
                             nn_dfinger_p50_mm=float(np.median(dfing[m])),
                             conflict_dfinger_p50_mm=(float(np.median(dfing[m & (da > 1)])) if (m & (da > 1)).any() else None),
                             nn_other_phase_frac=float((ph[nn_i[m, 0]] != G).mean()),
                             nn_other_can_frac=float((can[nn_i[m, 0]] != cn).mean())))
    write_rows(run, rows, "nn_summary.csv")
    # observation similarity vs action difference: quantiles of the 1-NN action difference by distance bin
    edges = np.quantile(nn_d[:, 0], np.linspace(0, 1, 21))
    b = np.clip(np.searchsorted(edges, nn_d[:, 0], side="right") - 1, 0, 19)
    sim = [dict(bin=i, dist_lo=float(edges[i]), dist_hi=float(edges[i + 1]), n=int((b == i).sum()),
                da_p50_mm=float(np.median(da[b == i])), da_p90_mm=float(np.percentile(da[b == i], 90)),
                da_p99_mm=float(np.percentile(da[b == i], 99)), da_max_mm=float(da[b == i].max())) for i in range(20)]
    write_rows(run, sim, "nn_similarity_bins.csv")
    # the conflicts: similar windows (1-NN distance at or below the overall median) with the largest action gap
    close = nn_d[:, 0] <= np.median(nn_d[:, 0])
    order = np.argsort(-np.where(close, da, -1))[:60]
    conf = [dict(seed=int(ep[i]), can=can[i], k=int(kk[i]), phase=ph[i], grip_mm=float(A[i]),
                 nn_seed=int(ep[nn_i[i, 0]]), nn_can=can[nn_i[i, 0]], nn_k=int(kk[nn_i[i, 0]]), nn_phase=ph[nn_i[i, 0]],
                 nn_grip_mm=float(A[nn_i[i, 0]]), action_diff_mm=float(da[i]), finger_diff_mm=float(dfing[i]),
                 nn_dist=float(nn_d[i, 0]))
            for i in order if close[i]]
    write_rows(run, conf, "nn_conflicts.csv")
    rng = np.random.default_rng(0)
    pick = rng.choice(n, min(4000, n), replace=False)
    with open(run / "nn_scatter.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "can", "nn_dist", "action_diff_mm"])
        for i in pick:
            w.writerow([ph[i], can[i], f"{nn_d[i, 0]:.4f}", f"{da[i]:.4f}"])
    big = da > 1
    return rows, dict(close_frac_gt1=float((da[close] > 1).mean()), close_frac_gt5=float((da[close] > 5).mean()),
                      conflict_gt1_dfinger_p50_mm=float(np.median(dfing[big])), all_dfinger_p50_mm=float(np.median(dfing)),
                      conflict_gt1_dfinger_lt05_frac=float((dfing[big] < 0.5).mean()),
                      n=n, median_dist=float(np.median(nn_d[:, 0])))


def open_loop(run, sets):
    """A: the policy on expert states (validation demonstrations; R0 on the evaluation seeds)."""
    rows = []
    for agent in AGENTS:
        pol = load_pol(agent)
        for name, cans in sets.items():
            acc = {}
            for c in cans:
                ks, X = diag.windows(c["obs"])
                if not len(X):
                    continue
                g, _ = diag.forward(pol, X)
                e = (g - c["label"][ks]) * 1e3
                ph = grp(c["phase"][ks])
                for G in set(ph.tolist()):
                    err_acc(acc, (G, c["can"]), e[ph == G].astype(np.float64))
            rows += err_rows(acc, mode=f"open:{name}", agent=agent)
    return rows


def loop_gain(run, cans_r0):
    """d(policy grip)/d(finger reading): the finger offset added to all H slots of the window, on R0 states.
    A gain near 1 makes the grip an integrator of its own error: the finger follows the command, the next
    window shows the moved finger, the next command follows it."""
    rows = []
    eps = 5e-4
    for agent in AGENTS:
        pol = load_pol(agent)
        acc = {}
        for c in cans_r0:
            ks, X = diag.windows(c["obs"])
            if not len(X):
                continue
            g0, _ = diag.forward(pol, X)
            X2 = X.copy()
            X2[:, :, 7] += eps
            g1, _ = diag.forward(pol, X2)
            X3 = X.copy()
            X3[:, -1, 7] += eps
            g2, _ = diag.forward(pol, X3)
            ph = grp(c["phase"][ks])
            # only where neither output is clipped (open: 0.04)
            ok = (g0 < 0.0399) & (g1 < 0.0399) & (g0 > 1e-4) & (g1 > 1e-4)
            for G in set(ph.tolist()):
                m = (ph == G) & ok
                A = acc.setdefault((G, c["can"]), [[], [], 0, 0])
                A[0].append((g1[m] - g0[m]) / eps); A[1].append((g2[m] - g0[m]) / eps)
                A[2] += int(((ph == G) & ~ok).sum()); A[3] += int((ph == G).sum())
        for (G, can), A in sorted(acc.items()):
            ga, gl = np.concatenate(A[0]), np.concatenate(A[1])
            rows.append(dict(agent=agent, phase=G, can=can, n=A[3], clipped_frac=A[2] / max(A[3], 1),
                             gain_all_p10=float(np.percentile(ga, 10)) if len(ga) else None,
                             gain_all_p50=float(np.median(ga)) if len(ga) else None,
                             gain_all_p90=float(np.percentile(ga, 90)) if len(ga) else None,
                             gain_last_p50=float(np.median(gl)) if len(gl) else None))
    write_rows(run, rows, "loop_gain.csv")
    return rows


def timing_check(run, train, val, pol):
    """H7: which expert action the window ending at obs_pre[k] predicts best. A ridge regression from the
    normalised window (the policy's input) to grip[k + lag], fit on the train split, MAE on the validation
    split, per lag and phase. Also without the finger reading (all H slots), to see how much the window's
    information about the target runs through the finger, i.e. through the previous command's effect."""
    def data(cans, lag, drop_finger):
        X, y, g = [], [], []
        for c in cans:
            ks, W = diag.windows(c["obs_pre"])
            n = len(c["grip"])
            m = (ks + lag >= 0) & (ks + lag < n)
            Z = ((W[m] - pol.norm.mean) / pol.norm.std)
            if drop_finger:
                Z = np.delete(Z, 7, axis=2)
            X.append(Z.reshape(m.sum(), -1)); y.append(c["grip"][ks[m] + lag] * 1e3); g.append(grp(c["phase"][ks[m]]))
        return np.concatenate(X), np.concatenate(y), np.concatenate(g)
    rows = []
    for drop in (False, True):
        for lag in (-3, -2, -1, 0, 1, 2, 3):
            Xt, yt, _ = data(train, lag, drop)
            Xv, yv, gv = data(val, lag, drop)
            A = np.c_[Xt, np.ones(len(Xt))]
            w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ yt)
            e = np.abs(np.c_[Xv, np.ones(len(Xv))] @ w - yv)
            row = dict(inputs="window without finger" if drop else "window", lag=lag, n_val=len(yv), val_mae_mm=float(e.mean()))
            for G in ("CLOSE", "TRIGGER", "TIGHTEN", "release"):
                row[f"val_mae_{G}_mm"] = float(e[gv == G].mean()) if (gv == G).any() else None
            rows.append(row)
    write_rows(run, rows, "timing_check.csv")
    return rows


def loss_balance(run, train):
    """H5: the two loss terms of bc.per_window_loss on the train windows, per checkpoint and phase (the raw,
    unclipped network output, as in training), and what a 1 mm grip error costs in the grip term."""
    rows = []
    for agent in AGENTS:
        pol = load_pol(agent)
        acc = {}
        for c in train:
            ks, W = diag.windows(c["obs_pre"])
            x = ((W - pol.norm.mean) / pol.norm.std).reshape(len(W), -1)
            for i in range(2):
                x = np.maximum(x @ pol.W[i] + pol.b[i], 0)
            y = (x @ pol.W[2] + pol.b[2]).astype(np.float64)
            e = y[:, 0] - (c["grip"][ks] - pol.norm.g_mean) / pol.norm.g_std
            hub = np.where(np.abs(e) <= 1, 0.5 * e ** 2, np.abs(e) - 0.5)
            t = c["trig"][ks].astype(float)
            bce = np.maximum(y[:, 1], 0) - y[:, 1] * t + np.log1p(np.exp(-np.abs(y[:, 1])))
            ph = grp(c["phase"][ks])
            for G in ("all",) + tuple(set(ph.tolist())):
                m = np.ones(len(ph), bool) if G == "all" else ph == G
                a = acc.setdefault(G, np.zeros(3))
                a += [m.sum(), hub[m].sum(), bce[m].sum()]
        for G, a in sorted(acc.items()):
            rows.append(dict(agent=agent, phase=G, n=int(a[0]), grip_huber=a[1] / a[0], trig_bce=a[2] / a[0],
                             grip_share=a[1] / (a[1] + a[2]), g_std_mm=pol.norm.g_std * 1e3,
                             huber_of_1mm=0.5 * (1e-3 / pol.norm.g_std) ** 2))
    write_rows(run, rows, "loss_balance.csv")
    return rows


# --- analysis of the rollouts ---------------------------------------------------------------------------------
def analyse(run, results):
    sp = demo_split()
    train, val = demo_cans(sp["train"]), demo_cans(sp["val"])
    log(f"demonstrations: train {sp['train']}, val {sp['val']} (test {sp['test']} not loaded)")
    rows = [x for r in results for x in r["rows"]]
    write_rows(run, rows, "episodes.csv")
    # gates against L2-D (same seeds, same read schedule)
    ref = {(r["cond"], r["agent"], int(r["seed"]), r["can"]): r for r in csv.DictReader(open(L2D / "episodes.csv"))}
    gmap = {"R0": "R0", "HO:start:expert": "R1", "HO:start:bc": "R3x"}
    gate = {}
    for x in rows:
        if x["cond"] in gmap:
            p = ref[(gmap[x["cond"]], x["agent"], x["seed"], x["can"])]
            g = gate.setdefault(x["cond"], [0, 0])
            g[0] += 1
            g[1] += any(str(x[k]) != p[k] for k in ("outcome_s3", "attempts", "f_pad_max_N", "time_s"))
    pre = [c.get("pre_handover_obs_equal") for r in results for c in r["cans"] if "pre_handover_obs_equal" in c]
    gate["pre_handover_obs_equal"] = [len(pre), len(pre) - int(sum(pre))]
    log(f"gates (compared, mismatched): {gate}")
    # task summary
    by = {}
    for r in rows:
        by.setdefault((r["cond"], r["agent"]), {})[(r["seed"], r["can"])] = r
    task = []
    for (cond, ag), d in sorted(by.items()):
        f = [r for (s, c), r in d.items() if c == "can_full"]
        e = [r for (s, c), r in d.items() if c == "can_empty"]
        seeds = sorted({s for s, _ in d})
        task.append(dict(cond=cond, agent=ag, n_seeds=len(seeds),
                         heavy_success=np.mean([r["outcome_s3"] == "sorted" for r in f]),
                         empty_success=np.mean([r["outcome_s3"] == "sorted" for r in e]),
                         both_success=np.mean([d[(s, "can_full")]["outcome_s3"] == "sorted" and
                                               d[(s, "can_empty")]["outcome_s3"] == "sorted" for s in seeds]),
                         empty_crush_rate=np.mean([r["crushed"] for r in e]),
                         heavy_drop_rate=np.mean([r["outcome_s3"] == "floor" for r in f]),
                         heavy_not_moved_rate=np.mean([r["outcome_s3"] == "not_moved" for r in f]),
                         empty_not_moved_rate=np.mean([r["outcome_s3"] == "not_moved" for r in e]),
                         heavy_peak_N_median=float(np.median([r["f_pad_max_N"] for r in f])),
                         empty_peak_N_median=float(np.median([r["f_pad_max_N"] for r in e])),
                         time_s_median=float(np.median([r["time_s"] for r in f + e]))))
    write_rows(run, task, "task_summary.csv")
    # paired: each handover against BC from the start (R3x) and against R0
    ok = lambda d, s, c: d[(s, c)]["outcome_s3"] == "sorted"
    pairs = []
    for ag in AGENTS:
        base = by[("HO:start:bc", ag)]
        for h in HANDOVERS:
            A = by[(f"HO:{h}:bc", ag)]
            for b_name, B in (("HO:start:bc", base), ("R0", by[("R0", "-")])):
                seeds = sorted({s for s, _ in A} & {s for s, _ in B})
                for can in CANS:
                    pairs.append(dict(agent=ag, a=f"HO:{h}:bc", b=b_name, can=can, n=len(seeds),
                                      **mcnemar([ok(A, s, can) for s in seeds], [ok(B, s, can) for s in seeds])))
    write_rows(run, pairs, "paired.csv")
    # open loop (A) vs closed loop (B)
    r0_dir = run / "r0_traces"
    r0 = []
    for s in sorted({r["seed"] for r in results}):
        for i, c in enumerate(pickle.load(open(r0_dir / f"{s}.pkl", "rb"))):
            r0.append(dict(can=CANS[i], obs=c["obs"], label=c["cmd"], phase=c["phase"]))
    val_sets = [dict(can=c["can"], obs=c["obs_pre"], label=c["grip"], phase=c["phase"]) for c in val]
    tr_sets = [dict(can=c["can"], obs=c["obs_pre"], label=c["grip"], phase=c["phase"]) for c in train]
    err = open_loop(run, {"train_demos": tr_sets, "val_demos": val_sets, "R0_eval": r0})
    closed = {}
    for r in results:
        if r["kind"] == "HO" and r["cond"] in ("HO:start:expert", "HO:start:bc"):
            merge(closed.setdefault((r["cond"], r["agent"]), {}), r["err"])
    for (cond, ag), acc in sorted(closed.items()):
        err += err_rows(acc, mode="closed:" + ("R1" if cond.endswith("expert") else "R3x"), agent=ag)
    write_rows(run, err, "open_vs_closed.csv")
    log("open/closed-loop errors written")
    loop_gain(run, r0)
    timing_check(run, train, val, load_pol("F0:10"))
    loss_balance(run, train)
    expert_distribution(run, train)
    _, nn_glob = nn_analysis(run, train, load_pol("F0:10"))
    log(f"NN: {nn_glob}")
    # first-error localisation
    fe = []
    for r in results:
        if r["kind"] != "HO":
            continue
        for c in r["cans"]:
            ev, evp = c.get("ev", {}), c.get("ev_phase", {})
            row = next(x for x in r["rows"] if x["can"] == c["can"])
            fe.append(dict(cond=r["cond"], agent=r["agent"], seed=r["seed"], can=c["can"], outcome=row["outcome_s3"],
                           f_pad_max_N=row["f_pad_max_N"], j_lift0=c["j_lift0"],
                           max_overgrip_contact_mm=c.get("max_overgrip_contact_mm"), max_abs_err_mm=c.get("max_abs_err_mm"),
                           **{k: v for k, v in ev.items()}, **{"phase_" + k[2:]: v for k, v in evp.items()}))
    write_rows(run, fe, "first_error.csv")
    fe_sum = []
    for cond in sorted({x["cond"] for x in fe}):
        for ag in AGENTS:
            for can in CANS:
                X = [x for x in fe if x["cond"] == cond and x["agent"] == ag and x["can"] == can]
                if not X:
                    continue
                d = dict(cond=cond, agent=ag, can=can, n=len(X))
                for k in ("k_act_any", "k_err_0.5", "k_err_1.0", "k_err_2.0", "k_force", "k_obs_any", "k_obs_div",
                          "k_p_div", "k_pad20", "k_attempt"):
                    v = [x[k] for x in X if x.get(k) is not None]
                    d[f"{k}_n"] = len(v)
                    d[f"{k}_median_s"] = float(np.median(v)) * DT if v else None
                    ph = [x.get("phase_" + k[2:]) for x in X if x.get(k) is not None]
                    d[f"{k}_mode_phase"] = max(set(ph), key=ph.count) if ph else None
                both = [x for x in X if x.get("k_err_1.0") is not None and x.get("k_obs_div") is not None]
                d["err1_before_obs_div_frac"] = (np.mean([x["k_err_1.0"] < x["k_obs_div"] for x in both]) if both else None)
                d["finger_dev_mm_at_lift0_median"] = (float(np.median([x["finger_dev_mm_at_lift0"] for x in X
                                                                       if x.get("finger_dev_mm_at_lift0") is not None]))
                                                      if any(x.get("finger_dev_mm_at_lift0") is not None for x in X) else None)
                fe_sum.append(d)
    write_rows(run, fe_sum, "first_error_summary.csv")
    # offset sweep: pad force by phase
    sens = []
    for r in results:
        if r["kind"] not in ("SENS", "R0"):
            continue
        for c in r["cans"]:
            row = next(x for x in r["rows"] if x["can"] == c["can"])
            sens.append(dict(cond=r["cond"], seed=r["seed"], can=c["can"], outcome=row["outcome_s3"], crushed=row["crushed"],
                             f_pad_max_N=row["f_pad_max_N"],
                             **{f"pad_mean_{G}": v[0] for G, v in c["pad_by_group"].items()},
                             **{f"pad_max_{G}": v[1] for G, v in c["pad_by_group"].items()}))
    write_rows(run, sens, "offset_cans.csv")
    ss = []
    for cond in sorted({x["cond"] for x in sens}, key=lambda s: 0.0 if s == "R0" else float(s[2:])):
        for can in CANS:
            X = [x for x in sens if x["cond"] == cond and x["can"] == can]
            g = lambda k: [x[k] for x in X if x.get(k) is not None]
            ss.append(dict(cond=cond, delta_mm=0.0 if cond == "R0" else float(cond[2:]), can=can, n=len(X),
                           success=np.mean([x["outcome"] == "sorted" for x in X]),
                           crush_rate=np.mean([x["crushed"] for x in X]),
                           floor_rate=np.mean([x["outcome"] == "floor" for x in X]),
                           not_moved_rate=np.mean([x["outcome"] == "not_moved" for x in X]),
                           peak_N_median=float(np.median(g("f_pad_max_N"))), peak_N_max=float(np.max(g("f_pad_max_N"))),
                           settle_mean_N=float(np.median(g("pad_mean_SETTLE"))) if g("pad_mean_SETTLE") else None,
                           transport_mean_N=float(np.median(g("pad_mean_TRANSPORT"))) if g("pad_mean_TRANSPORT") else None,
                           in_spec_grid=(cond == "R0" or float(cond[2:]) in SPEC_DELTAS_MM)))
    write_rows(run, ss, "offset_summary.csv")
    # force vs error, and example trajectories
    with open(run / "force_vs_error.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "agent", "seed", "can", "max_overgrip_contact_mm", "f_pad_max_N", "outcome"])
        for x in fe:
            if x["cond"] == "HO:start:expert":
                w.writerow([x["cond"], x["agent"], x["seed"], x["can"], x["max_overgrip_contact_mm"], x["f_pad_max_N"],
                            x["outcome"]])
        for x in sens:
            if x["cond"] != "R0":
                w.writerow([x["cond"], "-", x["seed"], x["can"], -float(x["cond"][2:]), x["f_pad_max_N"], x["outcome"]])
    with gzip.open(run / "examples.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "agent", "seed", "can", "k", "phase", "cmd_mm", "plan_mm", "pad_N", "finger_mm"])
        for r in results:
            for c in r["cans"]:
                t = c.get("traj")
                if t is None:
                    continue
                for j in range(len(t["phase"])):
                    w.writerow([r["cond"], r["agent"], r["seed"], c["can"], 2 * j, t["phase"][j],
                                round(float(t["cmd"][j]) * 1e3, 3), "" if np.isnan(t["plan"][j]) else round(float(t["plan"][j]) * 1e3, 3),
                                round(float(t["pad"][j]), 2), "" if np.isnan(t["finger"][j]) else round(float(t["finger"][j]) * 1e3, 3)])
    # R0 phase starts (median over seeds), for the timeline figure
    starts = []
    for i, can in enumerate(CANS):
        for G in ("DESCEND", "CLOSE", "SETTLE", "LIFT", "LIFT_SETTLE", "TRANSPORT"):
            ks = [int(np.argmax(grp(c["phase"]) == G)) for c in r0 if c["can"] == can and (grp(c["phase"]) == G).any()]
            starts.append(dict(can=can, phase=G, k_median=float(np.median(ks)), t_median_s=float(np.median(ks)) * DT))
    write_rows(run, starts, "r0_phase_starts.csv")
    return gate


# --- commands ----------------------------------------------------------------------------------------------
def cmd_run(a):
    global LOG
    seeds = list(range(START, START + a.n))
    cfg = dict(seeds=[seeds[0], seeds[-1]], agents=AGENTS, handovers=HANDOVERS, deltas_mm=DELTAS_MM,
               spec_deltas_mm=SPEC_DELTAS_MM, policies={ag: str(Path(pol_path(ag)).relative_to(ROOT)) for ag in AGENTS},
               demo_run=str(DEMO.relative_to(ROOT)), l2d_run=str(L2D.relative_to(ROOT)), test_split_used=False,
               new_training=False, thresholds=dict(tol_mm=TOL_MM, force_diff_N=F_DIFF_N, obs_div_std=OBS_DIV, p_div=P_DIV),
               note="checkpoints, threshold, model and data unchanged; diagnosis only")
    run = create_run(f"l2_grip_s{START}_n{a.n}", cfg)
    LOG = run / "log.txt"
    r0_dir = run / "r0_traces"
    r0_dir.mkdir()
    log(f"run dir {run}")
    t0 = time.time()
    results = list(run_pool([("R0", s, None, None, str(r0_dir)) for s in seeds]))
    log(f"stage 1 (R0 log) done in {time.time() - t0:.0f} s")
    tasks = [("HO", s, ag, ("start", tr), str(r0_dir)) for tr in ("expert", "bc") for ag in AGENTS for s in seeds]
    tasks += [("HO", s, ag, (h, "bc"), str(r0_dir)) for h in HANDOVERS for ag in AGENTS for s in seeds]
    tasks += [("SENS", s, None, d, str(r0_dir)) for d in DELTAS_MM for s in seeds]
    log(f"stage 2: {len(tasks)} rollouts")
    results += list(run_pool(tasks))
    with open(run / "results.pkl", "wb") as f:      # local only; the CSVs are the record
        pickle.dump(results, f)
    log(f"rollouts done in {time.time() - t0:.0f} s; analysing")
    gate = analyse(run, results)
    write_metrics(run, dict(wall_s=time.time() - t0, n_rollouts=len(results), gates=gate))
    log(f"done: {run}")


def cmd_analyse(a):
    global LOG
    run = Path(a.run)
    LOG = run / "log.txt"
    results = pickle.load(open(run / "results.pkl", "rb"))
    log("re-analysing saved results")
    gate = analyse(run, results)
    log(f"done; gates {gate}")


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
        from l2_grip_plots import main as plots
        plots(Path(a.run))
