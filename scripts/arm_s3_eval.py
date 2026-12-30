"""ARM-style step 3 (docs/arm/S3.md): crush limit on the empty can, grip strategies.

    python scripts/arm_s3_eval.py explore     # seeds 9000-9019: pipeline check, candidates included
    python scripts/arm_s3_eval.py eval        # seeds 9300-9399, judged against the frozen criteria
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_mass_eval import wilson  # noqa: E402

from panda_core.pool import POOL_INCIDENTS, POOL_RETRIES, run_pool  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

SEEDS = {"explore": (9000, 20), "eval": (9300, 100), "eval3b": (9500, 100)}   # eval3b: docs/arm/S3b.md
MUS = [1.0, 0.7, 0.5, 0.4, 0.3, 0.2]
_SCENE = None


def _task(args):
    global _SCENE
    from panda_core.eval.crush import CrushTask, run_crush_episode
    from panda_core.sim.sort_scene import SortScene
    strategy, f_crush, mu, seed, clearance, avoid = args
    if _SCENE is None:
        _SCENE = SortScene()
    s = _SCENE
    s.set_can_friction(mu)
    try:
        r = run_crush_episode(s, seed, strategy, CrushTask(f_crush), mu, clearance, avoid)
    finally:
        s.set_can_friction(1.0)
    return [dict(strategy=strategy, f_crush=f_crush, mu=mu, seed=seed, sim_unstable=r["sim_unstable"],
                 **{k: v for k, v in c.items()}) for c in r["cans"]]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _count(xs):
    out = {}
    for x in xs:
        out[x or "none"] = out.get(x or "none", 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=list(SEEDS))
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--only", default=None, help="comma-separated strategies (explore re-runs)")
    ap.add_argument("--seeds", default=None, help="explore only: first:count, e.g. 9000:60 (S3.md round 2)")
    ap.add_argument("--avoid", action="store_true", help="explore only: closing axis away from neighbouring cans")
    ap.add_argument("--clearance", type=float, default=None, help="explore only: palm clearance above the can top, m")
    ap.add_argument("--f-crush", default=None, help="explore only: comma-separated F_crush subset")
    a = ap.parse_args()
    from panda_core.eval import crush
    strategies = list(crush.STRATEGIES) + list(crush.CANDIDATES + crush.ROUND2 + crush.ROUND2B + crush.ROUND3 if a.cmd == "explore" else crush.EVAL_EXTRA + crush.EVAL_REPORT_ONLY)
    if a.cmd == "eval3b":
        strategies = list(crush.EVAL3B_REF + crush.EVAL3B_NEW)
    if a.cmd.startswith("eval") and os.environ.get("PVS_S3B"):
        raise SystemExit("PVS_S3B overrides are for exploration only")
    if a.cmd.startswith("eval"):   # the approved setup; explore flags do not apply
        a.avoid, a.clearance = crush.EVAL_AVOID, crush.EVAL_CLEARANCE
    if a.only:
        strategies = [s for s in strategies if s in a.only.split(",")]
    s0, n = SEEDS[a.cmd]
    grid = crush.F_CRUSH_GRID
    if a.cmd == "explore" and a.seeds:
        s0, n = map(int, a.seeds.split(":"))
    if a.cmd == "explore" and a.f_crush:
        grid = tuple(float(x) for x in a.f_crush.split(","))
    seeds = list(range(s0, s0 + n))
    run_dir = create_run(f"arm_s3_{a.cmd}_s{s0}", json.loads(json.dumps({
        "script": f"scripts/arm_s3_eval.py {a.cmd}", "seeds": seeds, "mus": MUS, "strategies": strategies, "sensing_candidates": list(crush.SENSING),
        "f_crush": grid, "m_trigger": crush.M_TRIGGER, "m_trigger_tare": crush.M_TRIGGER_TARE, "vec_trigger_N": crush.VEC_TRIGGER_N,
        "tactile3_sigma": crush.TACTILE3_SIGMA, "s3b": {k: getattr(crush, k) for k in crush.S3B_KNOBS}, "palm_clearance": a.clearance, "avoid_neighbours": a.avoid, "gentle_frac": crush.GENTLE_FRAC, "safety": crush.SAFETY,
        "m_crushable": crush.M_CRUSHABLE, "mu_task_min": crush.MU_TASK_MIN, "f_floor": crush.F_FLOOR,
        "torque_sigma": crush.TORQUE_SIGMA, "tactile_sigma": crush.TACTILE_SIGMA, "probe": crush.PROBE,
        "mass_cal": crush.MASS_CAL, "score": crush.SCORE, "grip": "STRONG (docs/arm/S2.md)",
        "criteria": "at F_crush 20: best sensing strategy sorted >= 95% per can, empty crushed <= 2%; beats "
                    "both fixed strategies on score, Wilson CIs of sorted-and-not-crushed not overlapping"})))
    t0 = time.perf_counter()
    # fixed_max does not depend on F_crush: run once, judge at every F_crush
    tasks = [(st, fc, mu, sd, a.clearance, a.avoid) for st in strategies for fc in (grid if st != "fixed_max" else [0.0])
             for mu in MUS for sd in seeds]
    rows = [r for ep in run_pool(_task, tasks, a.workers, log_dir=run_dir / "pool_logs") for r in ep]
    out = []
    for r in rows:
        if r["strategy"] != "fixed_max":
            out.append(r)
            continue
        for fc in grid:            # re-judge the crush rule at each F_crush
            q = dict(r, f_crush=fc)
            q["crushed"] = bool(q["mass_kg"] < crush.M_CRUSHABLE and q["f_pad_max_N"] > fc)
            q["outcome_s3"] = "crushed" if q["crushed"] else q["outcome"]
            q["score_s3"] = crush.SCORE[q["outcome_s3"]]
            out.append(q)
    rows = out
    summary = {}
    for st in strategies:
        for fc in grid:
            rs = [r for r in rows if r["strategy"] == st and r["f_crush"] == fc]
            e = [r for r in rs if r["can"] == "can_empty"]
            f = [r for r in rs if r["can"] == "can_full"]
            ok = sum(r["outcome_s3"] == "sorted" for r in rs)
            summary[f"{st}|{fc:g}"] = dict(
                empty_sorted=sum(r["outcome_s3"] == "sorted" for r in e) / len(e),
                empty_crushed=sum(r["crushed"] for r in e) / len(e),
                full_sorted=sum(r["outcome_s3"] == "sorted" for r in f) / len(f),
                score=sum(r["score_s3"] for r in rs), ok=ok, n=len(rs), ok_ci=wilson(ok, len(rs)),
                full_sorted_by_mu={str(mu): sum(r["outcome_s3"] == "sorted" for r in f if r["mu"] == mu) for mu in MUS},
                unstable=sum(r["sim_unstable"] for r in rs) // 2,
                full_f_transport_mean_N=_mean([r.get("ev_f_transport_mean_N") for r in f]),
                full_tilted=sum(float(r.get("ev_tilt_max_deg") or 0) > crush.TILT_DEG for r in f),
                empty_triggered=sum(bool(r.get("triggered")) for r in e),
                empty_m_peak_max=max([float(r["m_lift_peak"]) for r in e if r.get("m_lift_peak") not in (None, "")], default=None),
                full_m_peak_min=min([float(r["m_lift_peak"]) for r in f if r.get("m_lift_peak") not in (None, "")], default=None),
                full_first=sum(r["outcome_s3"] == "sorted" and int(r["attempts"]) == 1 for r in f) / len(f),
                empty_f_transport_mean_N=_mean([r.get("ev_f_transport_mean_N") for r in e]),
                rms_fd_mu1={c: _mean([r.get("rms_fd") for r in rs if r["can"] == c and r["mu"] == 1.0]) for c in ("can_empty", "can_full")},
                rms_mo_mu1={c: _mean([r.get("rms_mo") for r in rs if r["can"] == c and r["mu"] == 1.0]) for c in ("can_empty", "can_full")},
                full_lost_state=_count([r.get("ev_lost_state", "") for r in f if r["outcome_s3"] != "sorted"]))
    crit = None
    if a.cmd == "eval":
        fc = crush.F_CRUSH_CRITERION
        sens = list(crush.SENSING)
        best = max(sens, key=lambda st: summary[f"{st}|{fc:g}"]["score"])
        b = summary[f"{best}|{fc:g}"]
        fx = [summary[f"{st}|{fc:g}"] for st in ("fixed_max", "fixed_gentle")]
        crit = dict(best=best,
                    c1=b["empty_sorted"] >= 0.95 and b["full_sorted"] >= 0.95 and b["empty_crushed"] <= 0.02,
                    c2=all(b["score"] > x["score"] and b["ok_ci"][0] > x["ok_ci"][1] for x in fx))
    if a.cmd == "eval3b":          # S3b.md criteria, at F_crush 20
        fc = crush.F_CRUSH_CRITERION
        crit = {}
        for st in crush.EVAL3B_NEW:
            v = summary[f"{st}|{fc:g}"]
            c = dict(c1=v["empty_sorted"] >= 0.95 and v["full_sorted"] >= 0.95 and v["empty_crushed"] <= 0.02)
            if st != "early_max_mo":
                c["c2"] = v["full_first"] >= 0.95
            else:
                fd, mo = v["rms_fd_mu1"], v["rms_mo_mu1"]
                c["c3"] = all(fd[k] is not None and mo[k] <= fd[k] for k in fd) and v["empty_triggered"] == 0
            crit[st] = c
    write_metrics(run_dir, {"summary": summary, "criteria": crit, "wall_s": time.perf_counter() - t0,
                            "pool_reruns": POOL_RETRIES, "pool_incidents": POOL_INCIDENTS})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in summary.items():
        print(f"  {k:22s} E {v['empty_sorted']:.2f} crushed {v['empty_crushed']:.2f} | F {v['full_sorted']:.2f} "
              f"{v['full_sorted_by_mu']} | score {v['score']} ok {v['ok']}/{v['n']} unst {v['unstable']} "
              f"tiltF {v['full_tilted']} Ftr {v['full_f_transport_mean_N'] or 0:.1f} trigE {v['empty_triggered']} lost {v['full_lost_state']} "
              f"first {v['full_first']:.2f} FtrE {v['empty_f_transport_mean_N'] or 0:.1f} rmsFD {v['rms_fd_mu1']} rmsMO {v['rms_mo_mu1']} mE {v['empty_m_peak_max']} mF {v['full_m_peak_min']}")
    if crit:
        print("criteria", crit)


if __name__ == "__main__":
    main()
