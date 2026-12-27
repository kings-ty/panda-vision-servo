"""B1 stage 3 pre-check, part 2: N_min(m) re-tuned under the elliptic cone (docs/track-b/B1.md).

    python scripts/b1_grip_retune.py [--start 7000] [--seeds 20]

As `b1_mass_eval.py grip-tune` (pose_gt, kp 1400, mu as loaded = 1.0, noslip 5), with the
elliptic cone set after reset and a finer force grid at the low end.

N_min is the smallest force at which every seed still holds the object at release
(`held_at_release`). Stage 1 used full pick-and-place success; under the elliptic cone some
light objects (0.1 kg, seeds 7001/7007/7011) are held to the end but end up 57 mm from the
target after release at every force, so pick-and-place success does not measure the grip
there. Both counts are reported.
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_mass_eval import KP, TUNE_MASSES, GripMeter, _scene, grip_target  # noqa: E402

from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

FORCES = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]


def _task(args):
    import mujoco
    from panda_core.eval import a4
    seed, mass, force = args
    s = _scene(mass, KP)
    meter = GripMeter(s)

    def setup(c):
        s.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        c.after_lift = lambda ctl: grip_target(ctl, force, KP)
        c.tick_hooks.append(meter)
    try:
        r = a4.run_one(s, seed, "pose_gt", setup=setup)
    finally:
        s.close()
    return dict(seed=seed, mass_kg=mass, force_target_N=force, pnp_success=r["pnp_success"],
                held_at_release=bool(r["held_at_release"]), place_err_mm=r["place_err_mm"],
                failures=r["failures"], force_place_N=meter.mean_force("PLACE"),
                slide_transport_mm=meter.slide_mm("LIFT_SETTLE", "PLACE_GUARDED"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=7000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    from panda_core.eval import a4
    seeds = list(range(args.start, args.start + args.seeds))
    run_dir = create_run("b1_grip_retune_elliptic", {
        "script": "scripts/b1_grip_retune.py", "seeds": seeds, "masses_kg": TUNE_MASSES, "forces_N": FORCES,
        "gripper_kp": KP, "cone": "elliptic", "noslip": a4.NOSLIP, "mu": 1.0, "method": "pose_gt"})
    t0 = time.perf_counter()
    tasks = [(sd, m, f) for m in TUNE_MASSES for f in FORCES for sd in seeds]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_task, tasks, chunksize=4)
    table, n_min = {}, {}
    for m in TUNE_MASSES:
        for f in FORCES:
            rs = [r for r in rows if r["mass_kg"] == m and r["force_target_N"] == f]
            fp = [r["force_place_N"] for r in rs if r["force_place_N"] is not None]
            table[f"{m:.2f}/{f:g}"] = dict(pnp=sum(r["pnp_success"] for r in rs), n=len(rs),
                                           held=sum(r["held_at_release"] for r in rs),
                                           force_place_N_median=float(np.median(fp)) if fp else None)
        ok = [f for f in FORCES if all(r["held_at_release"] for r in rows if r["mass_kg"] == m and r["force_target_N"] == f)]
        n_min[f"{m:.2f}"] = min(ok) if ok else None
    pts = [(float(k), v) for k, v in n_min.items() if v is not None]
    fit = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1).tolist() if len(pts) >= 2 else None
    write_metrics(run_dir, {"table": table, "n_min_N": n_min, "n_min_fit_slope_intercept": fit,
                            "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir)
    for m in TUNE_MASSES:
        print(f"{m:.2f} kg held/pnp: " + " ".join(
            f"{f:g}N:{table[f'{m:.2f}/{f:g}']['held']}/{table[f'{m:.2f}/{f:g}']['pnp']}" for f in FORCES))
    print("N_min", n_min, "fit", fit)


if __name__ == "__main__":
    main()
