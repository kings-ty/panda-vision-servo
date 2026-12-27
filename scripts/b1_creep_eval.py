"""B1 stage 2: creep and slip onset across solver settings (docs/track-b/B1.md).

    python scripts/b1_creep_eval.py [--start 7000] [--seeds 10] [--solvers pyr,ell,...]

Per (solver, mass, gripper kp, seed): one hold_trial (5 s static hold, creep speed) and one
onset_trial (slowly growing downward load, F_t/F_n at onset). pose_gt grasp, A4 grasp config.
The decision rule (frozen in B1.md): a setting other than noslip passes if creep < 0.5 mm/s and
onset within +-10% of mu = 1.0, across the masses the grip can hold.
"""
import argparse
import multiprocessing as mp
import time

import numpy as np

from panda_core.runs import create_run, write_metrics, write_rows

MU = 1.0
MASSES = [0.05, 0.10, 0.30, 1.00]
KPS = [350.0, 1400.0]


def solvers():
    from panda_core.eval.creep import Solver as S
    return {s.name: s for s in [
        S("pyr"),
        S("pyr_ts1", timestep=0.001),
        S("pyr_imp10", impratio=10),
        S("pyr_imp10_ts1", impratio=10, timestep=0.001),
        S("pyr_ts1_sr2", timestep=0.001, solref_tc=0.002),
        S("ell", cone="elliptic"),
        S("ell_ts1", cone="elliptic", timestep=0.001),
        S("ell_imp10_ts1", cone="elliptic", impratio=10, timestep=0.001),
        S("ell_ts1_sr2", cone="elliptic", timestep=0.001, solref_tc=0.002),
        # noslip references (not eligible for the "other than noslip" rule)
        S("pyr_ns5", noslip=5),
        S("ell_ns5", cone="elliptic", noslip=5),
    ]}


def _task(args):
    name, seed, mass, kp = args
    from panda_core.eval.creep import hold_trial, onset_trial
    from panda_core.sim import SimScene
    sv = solvers()[name]
    scene = SimScene()
    try:
        h = hold_trial(scene, seed, mass, kp, sv)
        o = onset_trial(scene, seed, mass, kp, sv)
    finally:
        scene.close()
    row = {k: h.get(k) for k in ("seed", "mass_kg", "gripper_kp", "name", "cone", "impratio", "noslip",
                                 "timestep", "solref_tc", "reached_hold", "held_at_end", "creep_mm_s",
                                 "slide_lift_mm", "slide_hold_mm", "normal_N", "tangential_N", "ft_over_fn")}
    row["hold_failed_state"] = h.get("failed_state")
    for k in ("onset", "held_before_load", "rig_force_N", "normal_N", "tangential_N", "ft_over_fn",
              "load_over_fn", "failed_state"):
        row["onset_" + k] = o.get(k)
    for k, v in row.items():
        if isinstance(v, np.generic):
            row[k] = v.item()
    return row


def _q(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def summarise(rows, names, masses, kps):
    out = {}
    for n in names:
        for kp in kps:
            per_mass, ok_creep, ok_onset, held_all = {}, True, True, True
            for mm in masses:
                rs = [r for r in rows if r["name"] == n and r["gripper_kp"] == kp and r["mass_kg"] == mm]
                held = [r for r in rs if r["held_at_end"]]
                cr = [r["creep_mm_s"] for r in held]
                on = [r["onset_ft_over_fn"] for r in rs if r["onset_onset"]]
                unstable = sum("UNSTABLE" in (r["hold_failed_state"] or "", r["onset_failed_state"] or "") for r in rs)
                s = dict(n=len(rs), held_5s=len(held), unstable=unstable,
                         creep_med=_q(cr, 50), creep_max=_q(cr, 100),
                         slide_lift_med=_q([r["slide_lift_mm"] for r in rs if r["slide_lift_mm"] is not None], 50),
                         onset_n=len(on), onset_ratio_med=_q(on, 50), onset_ratio_min=_q(on, 0),
                         onset_ratio_max=_q(on, 100))
                per_mass[f"{mm:.2f}"] = s
                if len(held) < len(rs):
                    held_all = False
                    ok_creep = False
                elif s["creep_max"] is None or s["creep_max"] >= 0.5:
                    ok_creep = False
                if not on or len(on) < len(rs) or min(on) < 0.9 * MU or max(on) > 1.1 * MU:
                    ok_onset = False
            out[f"{n}|kp{kp:.0f}"] = dict(per_mass=per_mass, held_all=held_all, creep_pass=ok_creep,
                                          onset_pass=ok_onset, both_pass=ok_creep and ok_onset)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=7000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--solvers", default=None, help="comma list; default all")
    ap.add_argument("--masses", default=",".join(map(str, MASSES)))
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--name", default="b1_creep_eval")
    args = ap.parse_args()
    from dataclasses import asdict
    allsv = solvers()
    names = args.solvers.split(",") if args.solvers else list(allsv)
    masses = [float(x) for x in args.masses.split(",")]
    seeds = list(range(args.start, args.start + args.seeds))
    from panda_core.grasp import GraspConfig
    run_dir = create_run(args.name, {"script": "scripts/b1_creep_eval.py", "seeds": seeds, "masses_kg": masses,
                                     "gripper_kp": KPS, "solvers": [asdict(allsv[n]) for n in names],
                                     "mu": MU, "hold_s": 5.0, "creep_fit_after_s": 1.0,
                                     "onset": {"rate_N_s": 2.0, "slip_mm": 1.0, "settle_s": 1.0, "f_max_N": 60.0},
                                     "method": "pose_gt", "grasp_config": GraspConfig().to_dict()})
    tasks = [(n, s, mm, kp) for n in names for mm in masses for kp in KPS for s in seeds]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_task, tasks, chunksize=2)
    summary = summarise(rows, names, masses, KPS)
    write_metrics(run_dir, {"summary": summary, "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir)
    for key, s in summary.items():
        print(f"{key:22s} held_all={s['held_all']!s:5} creep_pass={s['creep_pass']!s:5} onset_pass={s['onset_pass']!s:5}")
        for mm, p in s["per_mass"].items():
            f = lambda v: "-" if v is None else f"{v:.2f}"
            print(f"   {mm}kg held {p['held_5s']}/{p['n']} unst {p['unstable']} creep med {f(p['creep_med'])} "
                  f"max {f(p['creep_max'])} lift {f(p['slide_lift_med'])}mm onset {p['onset_n']} "
                  f"ratio {f(p['onset_ratio_min'])}/{f(p['onset_ratio_med'])}/{f(p['onset_ratio_max'])}")


if __name__ == "__main__":
    main()
