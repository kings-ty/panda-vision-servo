"""A2 tuning on seeds 1000-1019 only: compares estimator variants and picks min_confidence.

    python scripts/a2_tune.py

min_confidence is the largest threshold that keeps at least 95% of the grasp-correct estimates
of the chosen variant valid, over home and pre_grasp. Evaluation seeds are never used here.
"""
import dataclasses

import numpy as np

from panda_core.eval.pose_eval import GATE_POSES, run_trials, summarise
from panda_core.perception.pose import PoseConfig
from panda_core.runs import create_run, write_metrics, write_rows

SEEDS = list(range(1000, 1020))
CHOSEN = "plane_prior"
VARIANTS = {
    "plane_prior": PoseConfig(),                                  # resting tilt fixed, 4-DOF
    "plane_prior_6dof": PoseConfig(upright=False),                # free 6-DOF ICP
    "plane_prior_4dof_then_6dof": PoseConfig(refine_6dof=True),
    "plane_prior_no_reflection_filter": PoseConfig(min_height=-1.0),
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
