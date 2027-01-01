"""ARM-style step 5b (docs/arm/S5.md): eight mixed objects, two bins, the sorting rule.

    python scripts/arm_s5_eval.py explore [--seeds 9000:50]   # exploration seeds
    python scripts/arm_s5_eval.py eval                        # seeds 9700-9799, frozen criteria
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_mass_eval import wilson  # noqa: E402

from panda_core.pool import POOL_INCIDENTS, POOL_RETRIES, run_pool  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

SEEDS = {"explore": (9000, 50), "eval": (9700, 100)}
MUS = [0.3, 1.0]
PICKED = ("can", "bottle", "carton")
_SCENE = None


def _task(args):
    global _SCENE
    mu, seed = args
    from panda_core.eval import mixed
    if _SCENE is None:
        _SCENE = mixed.make_scene()
    r = mixed.run_mixed_episode(_SCENE, seed, mu)
    ep = {k: v for k, v in r.items() if k != "objects"}
    return ep, [dict(seed=seed, mu=mu, **o) for o in r["objects"]]


def _rate(k, n):
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, rate=k / n if n else None, ci95=[lo, hi])


def judge(rows, eps):
    out = {}
    for mu in sorted({r["mu"] for r in rows}):
        rs = [r for r in rows if r["mu"] == mu]
        picked = [r for r in rs if r["kind"] in PICKED]
        cubes = [r for r in rs if r["kind"] == "cube"]
        empty = [r for r in rs if r["obj"] == "can_empty"]
        v = dict(sorted=_rate(sum(r["outcome"] == "sorted" for r in picked), len(picked)),
                 wrong_bin=_rate(sum(r["outcome"] == "wrong_bin" for r in picked), len(picked)),
                 cubes_stayed=_rate(sum(r["outcome"] == "stayed" for r in cubes), len(cubes)),
                 empty_crushed=_rate(sum(r["crushed"] for r in empty), len(empty)),
                 unstable=sum(e["sim_unstable"] for e in eps if e["mu"] == mu),
                 by_kind={k: _rate(sum(r["outcome"] == "sorted" for r in rs if r["kind"] == k),
                                   sum(r["kind"] == k for r in rs)) for k in PICKED},
                 outcomes={f"{k}:{o}": n for (k, o), n in sorted(Counter((r["kind"], r["outcome"]) for r in rs).items())},
                 floor_kind=dict(Counter(f"{r['kind']}:{r['floor_kind']}" for r in rs if r["floor_kind"])),
                 episodes_all_sorted=sum(e["n_sorted"] == e["n_pick"] for e in eps if e["mu"] == mu),
                 episodes=sum(e["mu"] == mu for e in eps))
        v["pass"] = dict(sorted=v["sorted"]["rate"] >= 0.90, wrong_bin=v["wrong_bin"]["rate"] <= 0.02,
                         cubes_stayed=v["cubes_stayed"]["rate"] >= 0.95,
                         empty_crushed=v["empty_crushed"]["rate"] <= 0.02, no_instability=v["unstable"] == 0)
        out[str(mu)] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=list(SEEDS))
    ap.add_argument("--seeds", default=None, help="explore only: START:N")
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    from panda_core.eval import crush, mixed
    s0, n = SEEDS[a.cmd]
    if a.cmd == "explore" and a.seeds:
        s0, n = map(int, a.seeds.split(":"))
    seeds = list(range(s0, s0 + n))
    cfg = {"script": f"scripts/arm_s5_eval.py {a.cmd}", "seeds": [s0, n], "mus": MUS,
           "objects": [dict(name=c.name, kind=c.kind, shape=c.shape, mass=c.mass, radius=c.radius,
                            half_x=c.half_x, height=c.height) for c in mixed.OBJECTS],
           "rule": mixed.RULE, "area": mixed.AREA, "min_gap": mixed.MIN_GAP, "grip_by_kind": mixed.GRIP_BY_KIND,
           "clear_fingers_m": mixed.CLEAR_FINGERS_M, "clear_carried_m": mixed.CLEAR_CARRIED_M,
           "release_clear_m": mixed.RELEASE_CLEAR_M, "f_crush": crush.F_CRUSH_CRITERION,
           "palm_clearance": crush.EVAL_CLEARANCE, "grip": "STRONG (docs/arm/S2.md)", "pose": "GT", "class": "GT label",
           "criteria": "per mu: picked sorted >= 90%, wrong bin <= 2%, cubes stayed >= 95%, empty can crushed <= 2%, no instability"}
    run = create_run(f"arm_s5_{a.cmd}_s{s0}", cfg)
    t0 = time.perf_counter()
    res = run_pool(_task, [(mu, sd) for mu in MUS for sd in seeds], a.workers, log_dir=run / "pool_logs")
    eps = [e for e, _ in res]
    rows = [r for _, rs in res for r in rs]
    write_rows(run, rows, "objects.csv")
    write_rows(run, eps, "episodes.csv")
    m = judge(rows, eps)
    write_metrics(run, dict(by_mu=m, all_pass=all(all(v["pass"].values()) for v in m.values()),
                            wall_s=time.perf_counter() - t0, pool_reruns=POOL_RETRIES, pool_incidents=POOL_INCIDENTS))
    for mu, v in m.items():
        print(f"mu {mu}: sorted {v['sorted']['k']}/{v['sorted']['n']} wrong {v['wrong_bin']['k']} cubes "
              f"{v['cubes_stayed']['k']}/{v['cubes_stayed']['n']} crushed {v['empty_crushed']['k']}/{v['empty_crushed']['n']} "
              f"unstable {v['unstable']} pass {v['pass']}")
        print("   ", v["outcomes"])
    print(run)


if __name__ == "__main__":
    main()
