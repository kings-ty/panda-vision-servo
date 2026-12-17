"""A2 tuning on seeds 1000-1099 only: compares estimator variants and picks min_confidence.

    python scripts/a2_tune.py

min_confidence is the largest threshold that keeps at least 95% of the grasp-correct estimates
of the chosen variant valid, over home and pre_grasp. Evaluation seeds are never used here.
"""
import dataclasses

import numpy as np

from panda_core.eval.pose_eval import GATE_POSES, run_trials, summarise
from panda_core.perception.pose import PoseConfig
from panda_core.runs import create_run, write_metrics, write_rows

# Retry 1 (docs/track-a/A2.md): 1000-1019 were the first attempt's tuning seeds (run
# runs/2026-12-16_a2_tune/, which also compares 6-DOF variants); 1020-1099 are added.
SEEDS = list(range(1000, 1100))
CHOSEN = "plane_prior"
LONG = tuple(x / 1000 for x in (-60, -40, -20, 20, 40, 60))
VARIANTS = {
    "plane_prior": PoseConfig(),                                  # R1 + R2
    "plane_prior_first_attempt": PoseConfig(rest="largest", free_space=False,
                                            min_confidence=0.26),
    "plane_prior_r1_only": PoseConfig(free_space=False),
    "plane_prior_r1_r2_r3": PoseConfig(long_offsets=LONG),
    "fpfh": PoseConfig(init="fpfh"),
}


def main():
    rows = run_trials(VARIANTS, SEEDS, GATE_POSES)
    ok = sorted(r["confidence"] for r in rows if r["variant"] == CHOSEN and r["grasp_ok"])
    thr = float(np.floor(ok[int(0.05 * len(ok))] * 100) / 100) if ok else 0.0
    metrics = {"chosen_variant": CHOSEN, "min_confidence": thr,
               "summary": summarise(rows, min_confidence=thr)}
    run = create_run("a2_tune", {
        "script": "scripts/a2_tune.py", "seeds": SEEDS, "poses": list(GATE_POSES),
        "variants": {k: dataclasses.asdict(v) for k, v in VARIANTS.items()},
        "threshold_rule": "largest t keeping >= 95% of grasp-correct estimates valid"})
    write_metrics(run, metrics)
    write_rows(run, rows)
    print(run)
    print("min_confidence", thr)
    for k, v in metrics["summary"].items():
        g = v["gate"]
        print(f"{k:34s} grasp(any valid) {g['grasp_ok_ignoring_valid']:.2f} "
              f"t_med {g['trans_mm_median_all']:.1f} rot_med {g['rot_sym_deg_median_all']:.1f} "
              f"ms {g['ms_median']:.0f}")


if __name__ == "__main__":
    main()
