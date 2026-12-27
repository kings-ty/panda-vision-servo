"""B1 stage 3 pre-check: does an unknown finger-object friction break the mass-based grip?
(docs/track-b/B1.md, "Pre-check for stage 3")

    python scripts/b1_friction_check.py [--start 7000] [--seeds 20]

Per (solver, mu, strategy, seed): one pick-and-place with pose_gt, the kp 1400 gripper and
torque noise sigma 0.10 Nm, as in stage 1's grasp comparison.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_mass_eval import CONDITIONS, GRASP_CONDITION, KP, MASS_RANGE, SAFETY, GripMeter, grip_target, wilson  # noqa: E402

from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

MUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
STRATEGIES = ["fixed_max", "estimate", "oracle_mu"]
SOLVERS = {"pyr_ns5": "pyramidal", "ell_ns5": "elliptic"}     # noslip 5 in both (a4.NOSLIP)
TUNE_RUN = "runs/2026-12-25_b1_grip_tune"
CAL_RUN = "runs/2026-12-25_b1_mass_estimate_s7000"


def _task(args):
    import mujoco
    from panda_core.estimation import MassProbe, TorqueNoise
    from panda_core.eval import a4
    from panda_core.sim import SimScene, variants
    seed, solver, mu, strategy, cal, fit = args
    _, sg, b = next(c for c in CONDITIONS if c[0] == GRASP_CONDITION)
    mass = variants.sample_mass(seed, *MASS_RANGE)
    s = SimScene()
    variants.set_object_mass(s, mass)
    variants.set_gripper_gain(s, KP)
    variants.set_grip_friction(s, mu)
    meter = GripMeter(s)
    probe = MassProbe(scale=cal["scale"], offset=cal["offset"])
    chosen = {}

    def after_lift(ctl):
        if strategy == "fixed_max":
            return 0.0
        est = probe.estimate()
        if strategy == "oracle_mu":
            m_used, mu_used = mass, mu
        else:
            m_used, mu_used = (est.mean if est is not None else MASS_RANGE[1]), 1.0
        force = SAFETY * max(fit[0] * m_used + fit[1], 0.0) / mu_used
        chosen.update(mass_used_kg=m_used, mu_used=mu_used, force_target_N=force)
        return grip_target(ctl, force, KP)

    def setup(c):
        # after reset: the object settles as in every other run; the cone applies to the grasp
        s.model.opt.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
                            "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[SOLVERS[solver]]
        c.robot.torque_noise = TorqueNoise(sg, b, seed=seed)
        c.tick_hooks += [probe, meter]
        c.after_lift = after_lift
    try:
        r = a4.run_one(s, seed, "pose_gt", setup=setup)
    finally:
        s.close()
    est = probe.estimate()
    return dict(seed=seed, solver=solver, mu=mu, strategy=strategy, mass_kg=mass,
                mass_hat_kg=est.mean if est else None, pnp_success=r["pnp_success"],
                grasp_success=r["grasp_success"], held_after_lift=r["held_after_lift"],
                held_at_release=bool(r["held_at_release"]), failures=r["failures"], attempts=r["attempts"],
                final_state=r["final_state"], sim_unstable=r["sim_unstable"],
                force_lift_N=meter.mean_force("LIFT_SETTLE"), force_place_N=meter.mean_force("PLACE"),
                slide_transport_mm=meter.slide_mm("LIFT_SETTLE", "PLACE_GUARDED"), **chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=7000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--solvers", default=",".join(SOLVERS))
    ap.add_argument("--mus", default=",".join(map(str, MUS)))
    ap.add_argument("--name", default="b1_friction_check")
    ap.add_argument("--tune", default=TUNE_RUN, help="run with n_min_fit_slope_intercept")
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    solvers = args.solvers.split(",")
    mus = [float(x) for x in args.mus.split(",")]
    fit = json.loads((Path(args.tune) / "metrics.json").read_text())["n_min_fit_slope_intercept"]
    cal = json.loads((Path(CAL_RUN) / "metrics.json").read_text())["calibration"]
    cal = cal.get("hold", cal)
    from panda_core.eval import a4
    run_dir = create_run(args.name, {
        "script": "scripts/b1_friction_check.py", "seeds": seeds, "mus": mus, "strategies": STRATEGIES,
        "solvers": {k: dict(cone=SOLVERS[k], noslip=a4.NOSLIP) for k in solvers}, "gripper_kp": KP,
        "mass_range_kg": MASS_RANGE, "safety": SAFETY, "torque_noise": GRASP_CONDITION,
        "n_min_fit_from": args.tune, "n_min_fit": fit, "calibration_from": CAL_RUN, "calibration": cal,
        "method": "pose_gt"})
    tasks = [(sd, sv, mu, st, cal, fit) for sv in solvers for mu in mus for st in STRATEGIES for sd in seeds]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_task, tasks, chunksize=2)
    summary = {}
    for sv in solvers:
        for mu in mus:
            for st in STRATEGIES:
                rs = [r for r in rows if r["solver"] == sv and r["mu"] == mu and r["strategy"] == st]
                k = sum(r["pnp_success"] for r in rs)
                fp = [r["force_place_N"] for r in rs if r["force_place_N"] is not None]
                h = sum(r["held_at_release"] is True for r in rs)
                summary[f"{sv}|{mu:.1f}|{st}"] = dict(
                    n=len(rs), pnp_success=k, pnp_ci95=wilson(k, len(rs)),
                    held_at_release=h, held_ci95=wilson(h, len(rs)),
                    force_place_N_mean=float(np.mean(fp)) if fp else None,
                    unstable=sum(bool(r["sim_unstable"]) for r in rs))
    write_metrics(run_dir, {"summary": summary, "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir)
    for sv in solvers:
        print(sv)
        print("  mu   " + "  ".join(f"{st:>16s}" for st in STRATEGIES))
        for mu in mus:
            cells = []
            for st in STRATEGIES:
                v = summary[f"{sv}|{mu:.1f}|{st}"]
                f = "-" if v["force_place_N_mean"] is None else f"{v['force_place_N_mean']:.1f}N"
                cells.append(f"{v['pnp_success']:2d}({v['held_at_release']:2d})/{v['n']} {f:>7s}")
            print(f"  {mu:.1f}  " + "  ".join(f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    main()
