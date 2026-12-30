"""Where does the ARM step-1 pipeline break? (docs/arm/STRESS_CB.md). Exploration seeds only.

    python scripts/arm_stress_cb.py          # seeds 9000-9019

C: finger-can friction mu in {1.0, 0.7, 0.5, 0.4, 0.3, 0.2}, cans upright.
B: cans knocked over (on their side) - none / empty / full / both, mu 1.0.
The pipeline is step 1's, unchanged: it still assumes the cans stand upright.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panda_core.pool import POOL_INCIDENTS, POOL_RETRIES, run_pool  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

MUS = [1.0, 0.7, 0.5, 0.4, 0.3, 0.2]
LYING = {"none": (False, False), "empty": (True, False), "full": (False, True), "both": (True, True)}
_SCENE = None


def _task(args):
    global _SCENE
    from panda_core.eval.sort import run_episode
    from panda_core.sim.sort_scene import SortScene
    axis, level, seed = args
    if _SCENE is None:
        _SCENE = SortScene()
    s = _SCENE
    s.set_can_friction(level if axis == "C" else 1.0)
    s.lying = LYING[level] if axis == "B" else (False, False)
    r = run_episode(s, seed)
    s.set_can_friction(1.0)
    s.lying = (False, False)
    return [dict(axis=axis, level=str(level), seed=seed, sim_unstable=r["sim_unstable"],
                 hand_bin_max_N=r["hand_bin_max_N"], **c) for c in r["cans"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    seeds = list(range(9000, 9000 + a.seeds))
    tasks = [("C", mu, sd) for mu in MUS for sd in seeds] + [("B", ly, sd) for ly in LYING for sd in seeds]
    run_dir = create_run("arm_stress_cb_s9000", json.loads(json.dumps({
        "script": "scripts/arm_stress_cb.py", "seeds": seeds, "mus": MUS, "lying": LYING,
        "pipeline": "ARM step 1, unchanged (pose_gt, upright assumption, A4 gripper kp 350)"})))
    t0 = time.perf_counter()
    rows = [r for ep in run_pool(_task, tasks, a.workers, log_dir=run_dir / "pool_logs") for r in ep]
    summary = {}
    for axis, levels in (("C", [str(m) for m in MUS]), ("B", list(LYING))):
        for lv in levels:
            for can in ("can_empty", "can_full"):
                rs = [r for r in rows if r["axis"] == axis and r["level"] == lv and r["can"] == can]
                summary[f"{axis}|{lv}|{can}"] = {k: sum(r["outcome"] == k for r in rs)
                                                 for k in ("sorted", "wrong_bin", "floor", "not_moved")}
    write_metrics(run_dir, {"summary": summary, "wall_s": time.perf_counter() - t0,
                            "pool_reruns": POOL_RETRIES, "pool_incidents": POOL_INCIDENTS})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in summary.items():
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
