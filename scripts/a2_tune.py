"""A2 tuning on seeds 1000-1099 only: compares estimator variants and picks min_confidence.

    python scripts/a2_tune.py

Threshold rule (retry 2, docs/track-a/A2.md). The first rule, "largest t keeping 95% of the
grasp-correct estimates valid", rejects about 5% of correct estimates by construction, which
caps ADD-S success near 95% x the share of correct estimates. Now, on the chosen variant:

- lo: the smallest t at which false-valid over home, pre_grasp and lower (the view where the
  estimator fails, used as the negative set) is at most 1%, half of criterion 3;
- hi: the largest t that rejects no grasp-correct home or pre_grasp estimate;
- min_confidence = (lo + hi) / 2, rounded to 0.01; lo if hi < lo.

Evaluation seeds are never used here.
"""
import dataclasses

import numpy as np

from panda_core.eval.pose_eval import GATE_POSES, run_trials, summarise
from panda_core.perception.pose import PoseConfig
from panda_core.runs import create_run, write_metrics, write_rows

# 1000-1019 were the first attempt's tuning seeds (runs/2026-12-16_a2_tune/, which also compares
# 6-DOF variants and fpfh); 1020-1099 were added in retry 1 (runs/2026-12-17_a2_tune/, which
# compares the long-axis inits, R3).
SEEDS = list(range(1000, 1100))
POSES = (*GATE_POSES, "lower")
CHOSEN = "plane_prior"
VARIANTS = {
    "plane_prior": PoseConfig(),                                   # retry 2
    "plane_prior_retry1": PoseConfig(check_points=4000, min_confidence=0.27),
    "plane_prior_first_attempt": PoseConfig(rest="largest", free_space=False,
                                            check_points=4000, min_confidence=0.26),
}
GRID = np.round(np.arange(0.0, 0.61, 0.01), 2)


def pick_threshold(rows):
    gate = [r for r in rows if r["pose"] in GATE_POSES]
    correct = [r["confidence"] for r in gate if r["grasp_ok"]]

    def false_valid(t):
        return sum(r["confidence"] >= t and not r["grasp_ok"] for r in rows) / len(rows)

    lo = next(float(t) for t in GRID if false_valid(t) <= 0.01)
    hi = max([float(t) for t in GRID if all(c >= t for c in correct)], default=0.0)
    thr = lo if hi < lo else float(np.round((lo + hi) / 2, 2))
    return thr, lo, hi, {float(t): false_valid(t) for t in GRID}


def main():
    rows = run_trials(VARIANTS, SEEDS, POSES)
    chosen = [r for r in rows if r["variant"] == CHOSEN]
    thr, lo, hi, fv_curve = pick_threshold(chosen)
    metrics = {"chosen_variant": CHOSEN, "min_confidence": thr, "lo": lo, "hi": hi,
               "false_valid_all_poses_by_threshold": fv_curve,
               "chosen_at_threshold": summarise(chosen, min_confidence=thr),
               "summary_own_thresholds": summarise(rows)}
    run = create_run("a2_tune", {
        "script": "scripts/a2_tune.py", "seeds": SEEDS, "poses": list(POSES),
        "variants": {k: dataclasses.asdict(v) for k, v in VARIANTS.items()},
        "threshold_rule": "midpoint of lo (false-valid <= 1% over all poses incl. lower) and "
                          "hi (no grasp-correct gate estimate rejected)"})
    write_metrics(run, metrics)
    write_rows(run, rows)
    print(run)
    print(f"min_confidence {thr} (lo {lo}, hi {hi})")
    g = metrics["chosen_at_threshold"][CHOSEN]["gate"]
    print(f"chosen at thr: valid {g['valid_rate']:.3f} grasp {g['grasp_success_rate']:.3f} "
          f"adds {g['adds_success_rate']:.3f} false_valid {g['false_valid_rate']:.3f}")


if __name__ == "__main__":
    main()
