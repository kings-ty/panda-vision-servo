"""A4 extension judgement: baseline scene and the A3 axes in closed loop, seeds 6000-6099
(docs/track-a/A4.md, "A4 extension").

    python scripts/a4_ext_eval.py [--start 6000] [--seeds 100] [--workers 7]

Tasks are (axis, level, method, 25-seed chunk); every task builds its own scene, so the order in
which a worker meets them does not matter (tests: history independence).
"""
import argparse
import dataclasses
import multiprocessing as mp
import time

from panda_core.control.trajectory import SPEED_MARGIN
from panda_core.eval import a4
from panda_core.grasp import GraspConfig
from panda_core.perception.pose import PoseConfig
from panda_core.runs import create_run, write_metrics, write_rows

_EST = None


def _task(args):
    global _EST
    axis, label, method, seeds = args
    from panda_core.perception.model import load_reference
    from panda_core.perception.pose import PoseEstimator
    from panda_core.sim import SimScene
    if _EST is None:
        c = PoseConfig()
        _EST = PoseEstimator(c, load_reference(c.reference, rest=c.rest))
    s = SimScene()
    rows = []
    try:
        for seed in seeds:
            r = a4.run_one(s, seed, method, _EST, level=a4.ext_level(axis, label))
            r["axis"] = axis
            rows.append(r)
    finally:
        s.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    chunks = [seeds[i:i + 25] for i in range(0, len(seeds), 25)]
    tasks = [(ax, lab, m, ch) for ax, lab, m in a4.ext_jobs() for ch in chunks]
    # HSV tasks are the slowest: start them first
    tasks.sort(key=lambda t: t[2] != "hsv_servo")
    t0 = time.perf_counter()
    rows = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, rs in enumerate(pool.imap_unordered(_task, tasks), 1):
            rows += rs
            print(f"{i}/{len(tasks)} done, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    wall = time.perf_counter() - t0
    rows.sort(key=lambda r: (r["axis"], r["level"], r["method"], r["seed"]))
    summary = a4.ext_summarise(rows)
    metrics = {"summary": summary, "gate": a4.ext_gate(summary),
               "breaking_points_pnp_lt_90pct": a4.ext_breaking_points(summary), "wall_s": wall}
    run_dir = create_run(f"a4_ext_eval_s{args.start}", {
        "script": "scripts/a4_ext_eval.py", "seeds": seeds, "jobs": a4.ext_jobs(),
        "levels": {ax: [dataclasses.asdict(lv) for lv in lvs] for ax, lvs in a4.EXT_AXES.items()},
        "grasp_config": GraspConfig().to_dict(), "pose_config": dataclasses.asdict(PoseConfig()),
        "noslip_iterations": a4.NOSLIP, "near_zone_m": a4.NEAR, "speed_margin": SPEED_MARGIN})
    write_metrics(run_dir, metrics)
    write_rows(run_dir, rows)
    print(run_dir, f"wall {wall / 60:.1f} min")
    for k, s in summary.items():
        print(f"{k:45s} pnp {s['pnp_success_rate']:.2f} [{s['pnp_ci95'][0]:.2f},{s['pnp_ci95'][1]:.2f}] "
              f"coll {s['collision_rate']:.2f} palm {s['palm_penetration_mm_max']:.1f} "
              f"table {s['table_force_place_N_max']:.1f}")
    print(metrics["gate"])
    print(metrics["breaking_points_pnp_lt_90pct"])


if __name__ == "__main__":
    main()
