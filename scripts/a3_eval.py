"""A3 evaluation: condition axes on seeds 4000-4099 (docs/track-a/A3.md).

    python scripts/a3_eval.py [--start 4000] [--seeds 100]

The A2 estimator is used as fixed in A2 (PoseConfig defaults, min_confidence 0.29).
"""
import argparse
import dataclasses
import time

from panda_core.eval.harness import AXES, breakdown, gt_noise_expected_grasp, run, summarise
from panda_core.perception.pose import PoseConfig
from panda_core.runs import create_run, write_metrics, write_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=100)
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    t0 = time.perf_counter()
    rows = run(seeds)
    wall = time.perf_counter() - t0
    summary = summarise(rows)
    metrics = {"summary": summary, "breakdown": breakdown(summary),
               "gt_noise_expected_grasp": gt_noise_expected_grasp(), "wall_s": wall}
    run_dir = create_run(f"a3_eval_s{args.start}", {
        "script": "scripts/a3_eval.py", "seeds": seeds,
        "axes": {a: [dataclasses.asdict(l) for l in ls] for a, ls in AXES.items()},
        "pose_config": dataclasses.asdict(PoseConfig())})
    write_metrics(run_dir, metrics)
    write_rows(run_dir, rows)
    print(run_dir, f"wall {wall / 60:.1f} min")
    for axis, levels in summary["perception"].items():
        for label, m in levels.items():
            g = summary["gt_noise"][axis][label]["grasp_success_rate"]
            print(f"{axis:12s} {label:18s} valid {m['valid_rate']:.2f} grasp "
                  f"{m['grasp_success_rate']:.3f} [{m['grasp_ci95'][0]:.2f},{m['grasp_ci95'][1]:.2f}]"
                  f" adds {m['adds_success_rate']:.3f} fv {m['false_valid_rate']:.3f} "
                  f"t {m['trans_mm_median_valid']} ms {m['ms_median']:.0f}  gt_noise {g:.2f}")
    print(metrics["breakdown"]["perception"])


if __name__ == "__main__":
    main()
