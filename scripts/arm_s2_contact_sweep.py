"""ARM step 2, contact-model choice (docs/arm/S2.md). Exploration seeds 9000-9019 only.

    python scripts/arm_s2_contact_sweep.py

Every variant: kp 1400, elliptic cone, noslip 5; both cans upright; finger-can mu 0.3 and 0.2
(where the draft's step 2 failed). multiccd + impratio 10 is left out: one episode ran past
6 min (others take 1-4 s); recorded in docs/arm/S2.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panda_core.pool import POOL_INCIDENTS, POOL_RETRIES, run_pool  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

VARIANTS = {   # name: (Grip kwargs beyond kp 1400 / elliptic, finger equality solref time constant)
    "plain": ({}, None),
    "impratio10": ({"impratio": 10.0}, None),
    "iter50": ({"iterations": 50}, None),
    "eq_solref_0.02": ({}, 0.02),
    "condim4": ({"can_condim": 4}, None),
    "condim6": ({"can_condim": 6}, None),
    "condim6_iter50": ({"can_condim": 6, "iterations": 50}, None),
    "multiccd": ({"multiccd": True}, None),
    "multiccd_iter50": ({"multiccd": True, "iterations": 50}, None),
    "multiccd_condim6": ({"multiccd": True, "can_condim": 6}, None),
    "multiccd_condim6_iter50": ({"multiccd": True, "can_condim": 6, "iterations": 50}, None),
}
MUS = [0.3, 0.2]
SEEDS = list(range(9000, 9020))
_SCENE = None


def _task(args):
    global _SCENE
    from panda_core.eval.sort import Grip, run_episode
    from panda_core.sim.sort_scene import SortScene
    name, mu, seed = args
    if _SCENE is None:
        _SCENE = SortScene()
    s = _SCENE
    kw, eq = VARIANTS[name]
    eq0 = float(s.model.eq_solref[0, 0])
    s.set_can_friction(mu)
    if eq is not None:
        s.model.eq_solref[0, 0] = eq
    try:
        r = run_episode(s, seed, grip=Grip(kp=1400.0, cone="elliptic", **kw))
    finally:
        s.set_can_friction(1.0)
        s.model.eq_solref[0, 0] = eq0
    return [dict(variant=name, mu=mu, seed=seed, sim_unstable=r["sim_unstable"], wall_s=r["wall_s"],
                 outcome5=c["floor_kind"] or c["outcome"], **c) for c in r["cans"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    run_dir = create_run("arm_s2_contact_sweep_s9000", json.loads(json.dumps({
        "script": "scripts/arm_s2_contact_sweep.py", "seeds": SEEDS, "mus": MUS,
        "variants": {k: {"grip": v[0], "eq_solref": v[1]} for k, v in VARIANTS.items()},
        "fixed": "kp 1400, elliptic, noslip 5, pose_gt, both cans upright"})))
    t0 = time.perf_counter()
    tasks = [(v, mu, sd) for v in VARIANTS for mu in MUS for sd in SEEDS]
    rows = [r for ep in run_pool(_task, tasks, a.workers, log_dir=run_dir / "pool_logs", timeout_s=600) for r in ep]
    table = {}
    for v in VARIANTS:
        for mu in MUS:
            rs = [r for r in rows if r["variant"] == v and r["mu"] == mu]
            table[f"{v}|{mu}"] = {c[4:]: sum(r["outcome"] == "sorted" for r in rs if r["can"] == c)
                                  for c in ("can_empty", "can_full")}
            table[f"{v}|{mu}"]["unstable_eps"] = sum(r["sim_unstable"] for r in rs) // 2
    write_metrics(run_dir, {"sorted_of_20": table, "wall_s": time.perf_counter() - t0,
                            "pool_reruns": POOL_RETRIES, "pool_incidents": POOL_INCIDENTS})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in table.items():
        print(f"  {k:32s} {v}")


if __name__ == "__main__":
    main()
