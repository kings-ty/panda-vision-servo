"""A2 evaluation on seeds never used for tuning.

    python scripts/a2_pose_eval.py [--start 2000] [--seeds 100]

Retry 1 judges on 2000-2099, used here for the first time; 0-99 were looked at in the first
attempt's failure analysis and are kept for comparison only (docs/track-a/A2.md).

Methods plane_prior and fpfh, each with the decimated (gate) and full reference, on home and
pre_grasp (gate) and lower (reported only).
"""
import argparse
import dataclasses

from panda_core.eval.pose_eval import gate, run_trials, summarise
from panda_core.perception.pose import PoseConfig
from panda_core.runs import create_run, write_metrics, write_rows

VARIANTS = {
    "plane_prior": PoseConfig(),
    "plane_prior_full_ref": PoseConfig(reference="full"),
    "plane_prior_first_attempt": PoseConfig(rest="largest", free_space=False,
                                            min_confidence=0.26),
    "fpfh": PoseConfig(init="fpfh"),
    "fpfh_full_ref": PoseConfig(init="fpfh", reference="full"),
}
POSES = ("home", "pre_grasp", "lower")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=100)
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    rows = run_trials(VARIANTS, seeds, POSES)
    summary = summarise(rows)
    metrics = {"summary": summary,
               "gate": {k: gate(v["gate"]) for k, v in summary.items()}}
    run = create_run(f"a2_pose_eval_s{args.start}", {
        "script": "scripts/a2_pose_eval.py", "seeds": seeds, "poses": list(POSES),
        "gate_poses": ["home", "pre_grasp"],
        "variants": {k: dataclasses.asdict(v) for k, v in VARIANTS.items()}})
    write_metrics(run, metrics)
    write_rows(run, rows)
    print(run)
    for k, v in summary.items():
        g = v["gate"]
        print(f"{k:26s} valid {g['valid_rate']:.2f} grasp {g['grasp_success_rate']:.3f} "
              f"adds {g['adds_success_rate']:.3f} false_valid {g['false_valid_rate']:.3f} "
              f"t_med {g['trans_mm_median_valid']} rot_med {g['rot_sym_deg_median_valid']} "
              f"ms {g['ms_median']:.0f}  gate {metrics['gate'][k]['all']}")
        if "lower" in v:
            lo = v["lower"]
            print(f"{'':26s} lower: grasp {lo['grasp_success_rate']:.2f} "
                  f"(ignoring valid {lo['grasp_ok_ignoring_valid']:.2f})")


if __name__ == "__main__":
    main()
