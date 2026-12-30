"""ARM-style step 2 (docs/arm/S2-S4.md): a grip that holds. Both cans upright, finger-can friction
mu over a grid, step 1's grip (kp 350, pyramidal), the draft's step 2 (kp 1400, elliptic) and the chosen
step 2 (as the draft, plus multiccd and condim 6 on the cans; docs/arm/S2.md).

    python scripts/arm_s2_eval.py explore     # seeds 9000-9019: checks the pipeline only
    python scripts/arm_s2_eval.py eval        # seeds 9200-9299, judged against the frozen criteria
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panda_core.pool import POOL_INCIDENTS, POOL_RETRIES, run_pool  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

SEEDS = {"explore": (9000, 20), "eval": (9200, 100)}
MUS = [1.0, 0.7, 0.5, 0.4, 0.3, 0.2]
GRIPS = ("STEP1", "STRONG_PLAIN", "STRONG")
OUTCOMES = ("sorted", "wrong_bin", "dropped", "displaced", "not_moved")
_SCENE = None


def _task(args):
    global _SCENE
    from panda_core.eval import sort
    from panda_core.sim.sort_scene import SortScene
    grip, mu, seed = args
    if _SCENE is None:
        _SCENE = SortScene()
    s = _SCENE
    s.set_can_friction(mu)
    try:
        r = sort.run_episode(s, seed, grip=getattr(sort, grip))
    finally:
        s.set_can_friction(1.0)
    return [dict(grip=grip, mu=mu, seed=seed, sim_unstable=r["sim_unstable"], hand_bin_max_N=r["hand_bin_max_N"],
                 outcome5=c["floor_kind"] or c["outcome"], **c) for c in r["cans"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=list(SEEDS))
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    from panda_core.eval import sort
    s0, n = SEEDS[a.cmd]
    seeds = list(range(s0, s0 + n))
    run_dir = create_run(f"arm_s2_{a.cmd}_s{s0}", json.loads(json.dumps({
        "script": f"scripts/arm_s2_eval.py {a.cmd}", "seeds": seeds, "mus": MUS, "pose_source": "pose_gt",
        "grips": {g: getattr(sort, g).__dict__ for g in GRIPS}, "noslip": sort.NOSLIP,
        "lifted_m": sort.LIFTED_M,
        "criteria": "STRONG: sorted >= 95% per can over all mu, wrong_bin = 0, sim_unstable = 0 (docs/arm/S2-S4.md)"})))
    t0 = time.perf_counter()
    tasks = [(g, mu, sd) for g in GRIPS for mu in MUS for sd in seeds]
    rows = [r for ep in run_pool(_task, tasks, a.workers, log_dir=run_dir / "pool_logs") for r in ep]
    table = {}
    for g in GRIPS:
        for mu in MUS:
            for can in ("can_empty", "can_full"):
                rs = [r for r in rows if r["grip"] == g and r["mu"] == mu and r["can"] == can]
                table[f"{g}|{mu}|{can}"] = {k: sum(r["outcome5"] == k for r in rs) for k in OUTCOMES}
    strong = [r for r in rows if r["grip"] == "STRONG"]
    per_can = {c: sum(r["outcome"] == "sorted" for r in strong if r["can"] == c) /
               max(1, sum(r["can"] == c for r in strong)) for c in ("can_empty", "can_full")}
    crit = dict(c1_sorted_per_can=all(v >= 0.95 for v in per_can.values()),
                c2_wrong_bin=sum(r["outcome"] == "wrong_bin" for r in strong) == 0,
                c3_stable=sum(r["sim_unstable"] for r in strong) == 0)
    write_metrics(run_dir, {"table": table, "strong_sorted_frac": per_can,
                            "criteria": crit if a.cmd == "eval" else None,
                            "wall_s": time.perf_counter() - t0, "pool_reruns": POOL_RETRIES,
                            "pool_incidents": POOL_INCIDENTS})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in table.items():
        print(f"  {k:28s} {v}")
    print("STRONG sorted per can", per_can)
    if a.cmd == "eval":
        print("criteria", crit)


if __name__ == "__main__":
    main()
