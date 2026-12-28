"""ARM-style benchmark step 1 (docs/arm/S1.md): two cans (empty 15 g, full 350 g) into the green bin.

    python scripts/arm_s1_eval.py explore     # seeds 9000-9019, grounds the criteria only
    python scripts/arm_s1_eval.py eval        # seeds 9100-9199, judged against the frozen criteria
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panda_core.pool import POOL_INCIDENTS, POOL_RETRIES, run_pool  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

SEEDS = {"explore": (9000, 20), "eval": (9100, 100)}
_SCENE = None


def _task(seed):
    global _SCENE
    from panda_core.eval.sort import run_episode
    from panda_core.sim.sort_scene import SortScene
    if _SCENE is None:                       # one scene per worker; reset() is seeded
        _SCENE = SortScene()
    r = run_episode(_SCENE, seed)
    return [dict(seed=seed, ep_score=r["score"], ep_time_s=r["time_s"], sim_unstable=r["sim_unstable"],
                 hand_bin_max_N=r["hand_bin_max_N"], can_wall_max_N=r["can_wall_max_N"], **c) for c in r["cans"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=list(SEEDS))
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    from panda_core.eval.sort import SCORE, SLOT_OFFSETS, TARGET_BIN
    from panda_core.sim.sort_scene import BINS, CAN_AREA, CAN_AREA_HALF, CANS
    s0, n = SEEDS[a.cmd]
    seeds = list(range(s0, s0 + n))
    plain = lambda x: json.loads(json.dumps(x))      # tuples -> lists for the YAML config
    run_dir = create_run(f"arm_s1_{a.cmd}_s{s0}", plain({
        "script": f"scripts/arm_s1_eval.py {a.cmd}", "seeds": seeds, "pose_source": "pose_gt",
        "cans": [c.__dict__ for c in CANS], "bins": [b.__dict__ for b in BINS], "target_bin": TARGET_BIN,
        "can_area": CAN_AREA, "can_area_half": CAN_AREA_HALF, "slots": SLOT_OFFSETS, "score": SCORE,
        "criteria": "sorted >= 190/200 cans, wrong_bin = 0, floor <= 4/200 (docs/arm/S1.md)"}))
    t0 = time.perf_counter()
    eps = run_pool(_task, seeds, a.workers, log_dir=run_dir / "pool_logs")
    rows = [r for ep in eps for r in ep]
    cnt = lambda k, rs=rows: sum(r["outcome"] == k for r in rs)
    per_can = {c.name: {k: cnt(k, [r for r in rows if r["can"] == c.name]) for k in SCORE} for c in CANS}
    out = dict(n_cans=len(rows), outcomes={k: cnt(k) for k in SCORE}, per_can=per_can,
               score_total=sum(r["score"] for r in rows), score_max=10 * len(rows),
               episodes_all_sorted=sum(all(r["outcome"] == "sorted" for r in ep) for ep in eps),
               tilt_deg_max=max(r["tilt_deg"] for r in rows),
               slot_err_mm_max=max(r["slot_err_mm"] for r in rows if r["outcome"] == "sorted") if cnt("sorted") else None,
               hand_bin_max_N=max(r["hand_bin_max_N"] for r in rows),
               can_wall_max_N=max(r["can_wall_max_N"] for r in rows),
               sim_unstable=sum(r["sim_unstable"] for r in rows),
               ep_time_s_median=sorted(ep[0]["ep_time_s"] for ep in eps)[len(eps) // 2])
    crit = dict(c1_sorted=cnt("sorted") >= 0.95 * len(rows), c2_wrong_bin=cnt("wrong_bin") == 0,
                c3_floor=cnt("floor") <= 0.02 * len(rows))
    write_metrics(run_dir, {"summary": out, "criteria": crit if a.cmd == "eval" else None,
                            "wall_s": time.perf_counter() - t0, "pool_reruns": POOL_RETRIES,
                            "pool_incidents": POOL_INCIDENTS})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in out.items():
        print(f"  {k}: {v}")
    if a.cmd == "eval":
        print("criteria", crit)
    for r in rows:
        if r["outcome"] != "sorted":
            print("  not sorted:", r["seed"], r["can"], r["outcome"], r["final_state"], r["failures"], r["final_xyz"])


if __name__ == "__main__":
    main()
