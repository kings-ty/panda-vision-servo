"""R1 (docs/ros/R1.md): the no-ROS reference rows, and the comparison with the ROS run's rows.

    python3 scripts/r1_compare.py ref --out /out/ref_rows.json [--seeds 9600:10] [--mu 0.2]
    python3 scripts/r1_compare.py compare /out/ref_rows.json /out/ros_rows.json [--extra /out/extra.json]
"""
import argparse
import json
import time

from panda_core.eval import crush
from panda_core.sim.sort_scene import SortScene

KEYS = ("outcome_s3", "attempts", "f_pad_max_N", "time_s", "crushed", "final_state")


def ref(a):
    s0, n = map(int, a.seeds.split(":"))
    sc = SortScene()
    rows, t0 = [], time.perf_counter()
    for st in a.strategies.split(","):
        for seed in range(s0, s0 + n):
            sc.set_can_friction(a.mu)
            r = crush.run_crush_episode(sc, seed, st, crush.CrushTask(crush.F_CRUSH_CRITERION), a.mu,
                                        crush.EVAL_CLEARANCE, crush.EVAL_AVOID)
            sc.set_can_friction(1.0)
            rows += [dict(strategy=st, seed=seed, mu=a.mu, **{k: c[k] for k in ("can",) + KEYS}) for c in r["cans"]]
    json.dump(dict(rows=rows, wall_s=time.perf_counter() - t0), open(a.out, "w"))
    print(a.out, len(rows), "rows")


def compare(a):
    from panda_core.runs import create_run, write_metrics
    A, B = json.load(open(a.ref)), json.load(open(a.ros))
    key = lambda r: (r["strategy"], r["seed"], r["can"])
    ra, rb = {key(r): r for r in A["rows"]}, {key(r): r for r in B["rows"]}
    diffs = []
    for k in sorted(set(ra) | set(rb)):
        x, y = ra.get(k), rb.get(k)
        if x is None or y is None:
            diffs.append(dict(key=k, missing="ref" if x is None else "ros"))
            continue
        for f in KEYS:
            same = abs(x[f] - y[f]) <= 1e-9 if isinstance(x[f], float) else x[f] == y[f]
            if not same:
                diffs.append(dict(key=k, field=f, ref=x[f], ros=y[f]))
    extra = json.load(open(a.extra)) if a.extra else {}
    run = create_run("r1_ros_vs_noros", dict(script="scripts/r1_compare.py compare", host=extra.get("host"),
                                            ref_rows=len(A["rows"]), ros_rows=len(B["rows"])))
    summary = {}
    for st in sorted({r["strategy"] for r in A["rows"]}):
        rs = [r for r in B["rows"] if r["strategy"] == st]
        summary[st] = {c: dict(sorted=sum(r["outcome_s3"] == "sorted" for r in rs if r["can"] == c),
                               crushed=sum(bool(r["crushed"]) for r in rs if r["can"] == c),
                               n=sum(r["can"] == c for r in rs)) for c in ("can_empty", "can_full")}
    write_metrics(run, dict(identical=not diffs, n_compared=len(ra), diffs=diffs[:50], ros_summary=summary,
                            ros_calls=B.get("calls"), ros_wall_s=B.get("wall_s"), ref_wall_s=A.get("wall_s"), **extra))
    json.dump(B, open(run / "ros_rows.json", "w"))
    json.dump(A, open(run / "ref_rows.json", "w"))
    print(run, "identical:", not diffs, "compared", len(ra), "diffs", len(diffs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ref", "compare"])
    ap.add_argument("ref", nargs="?")
    ap.add_argument("ros", nargs="?")
    ap.add_argument("--out", default="/out/ref_rows.json")
    ap.add_argument("--seeds", default="9600:10")
    ap.add_argument("--mu", type=float, default=0.2)
    ap.add_argument("--strategies", default="early_max_tare,fixed_gentle")
    ap.add_argument("--extra", default=None)
    a = ap.parse_args()
    (ref if a.cmd == "ref" else compare)(a)
