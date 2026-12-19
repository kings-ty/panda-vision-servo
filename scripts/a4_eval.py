"""A4 evaluation: pose grasp vs the original HSV servo on seeds 5000-5099 (docs/track-a/A4.md).

    python scripts/a4_eval.py [--start 5000] [--seeds 100]

One process per method; each method sees the seeds in the same order.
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


def _one(args):
    method, seeds = args
    return a4.run(seeds, methods=(method,), log=lambda s: None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=100)
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(len(a4.METHODS)) as pool:
        per_method = pool.map(_one, [(m, seeds) for m in a4.METHODS])
    wall = time.perf_counter() - t0
    rows = [r for rs in per_method for r in rs]
    summary = a4.summarise(rows)
    metrics = {"summary": summary, "gate": a4.gate(summary), "wall_s": wall}
    run_dir = create_run(f"a4_eval_s{args.start}", {
        "script": "scripts/a4_eval.py", "seeds": seeds, "methods": list(a4.METHODS),
        "grasp_config": GraspConfig().to_dict(), "pose_config": dataclasses.asdict(PoseConfig()),
        "recovery_offset_m": a4.RECOVERY_OFFSET, "near_zone_m": a4.NEAR,
        "speed_margin": SPEED_MARGIN})
    write_metrics(run_dir, metrics)
    write_rows(run_dir, rows)
    print(run_dir, f"wall {wall / 60:.1f} min")
    for m, s in summary.items():
        print(f"{m:26s} grasp {s['grasp_success_rate']:.2f} pnp {s['pnp_success_rate']:.2f} "
              f"[{s['pnp_ci95'][0]:.2f},{s['pnp_ci95'][1]:.2f}] coll {s['collision_rate']:.2f}")
    print(metrics["gate"])


if __name__ == "__main__":
    main()
