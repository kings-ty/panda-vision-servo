"""B1 stage 1: mass from joint torques, and grip force set from the estimate (docs/track-b/B1.md).

    python scripts/b1_mass_eval.py grip-tune  [--start 7000 --seeds 20]   # N_min(m), tuning seeds
    python scripts/b1_mass_eval.py estimate   --start 7000|8000 [--seeds 100] [--cal <tuning run>] [--vary-speed]
    python scripts/b1_mass_eval.py grasp      --start 8000 [--seeds 100] --tune <grip-tune run> --cal <estimate run>

All runs: pose_gt (B1.md: the hand-camera view changes slightly with mass through the scene's
centre-of-mass-tracking light), noslip as in A4, gripper kp 1400 unless the strategy says
otherwise. Each seed's mass comes from variants.sample_mass, its own stream.

estimate: one run per seed records the exact tau_ext and regressor during the lift hold; the
sensor-noise conditions are applied to that record afterwards with seeded noise. This equals
running with noise, because the noise is additive and nothing before the hold reads tau_ext.

grasp: strategies (all with the same seed and mass):
  fixed_a4   A4's gripper (kp 350, target 0) for the whole run
  fixed_max  kp 1400, target 0 for the whole run (about 31 N)
  estimate   kp 1400, target 0 for the lift; then a transport grip from the noisy estimate
  oracle     as estimate, with the true mass
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from panda_core.runs import create_run, write_metrics, write_rows

KP = 1400.0
KP_A4 = 350.0
MASS_RANGE = (0.05, 1.0)
CONDITIONS = [  # (label, sigma Nm, bias_sigma Nm)
    ("clean", 0.0, 0.0), ("s0.05", 0.05, 0.0), ("s0.10", 0.10, 0.0), ("s0.10_b0.5", 0.10, 0.5)]
GRASP_CONDITION = "s0.10"
SAFETY = 1.5
TUNE_MASSES = [0.1, 0.3, 0.5, 0.7, 1.0]
TUNE_FORCES = [4.0, 8.0, 12.0, 16.0, 24.0]


# --- shared ---------------------------------------------------------------------------------
class GripMeter:
    """Evaluation hook (sees MjData): finger-object normal force and object slide in the hand."""

    def __init__(self, scene):
        import mujoco
        self.mj, self.s = mujoco, scene
        m = scene.model
        self.fingers = {m.body("left_finger").id, m.body("right_finger").id}
        self.hand = m.body("hand").id
        self.f6 = np.zeros(6)
        self.by_state: dict[str, list] = {}
        self.rel: dict[str, list] = {}

    def __call__(self, ctl):
        m, d = self.s.model, self.s.data
        f = 0.0
        for i, c in enumerate(d.contact[:d.ncon]):
            bs = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
            if self.s.object_body in bs and bs & self.fingers:
                self.mj.mj_contactForce(m, d, i, self.f6)
                f += abs(self.f6[0])
        Rh = d.xmat[self.hand].reshape(3, 3)
        rel = float((Rh.T @ (d.xpos[self.s.object_body] - d.xpos[self.hand]))[2])
        self.by_state.setdefault(ctl.state, []).append(f)
        self.rel.setdefault(ctl.state, []).append(rel)

    def mean_force(self, state):
        v = self.by_state.get(state)
        return float(np.mean(v)) if v else None

    def slide_mm(self, a, b):
        """Object movement down the fingers from the end of state a to the start of state b."""
        if a in self.rel and b in self.rel:
            return 1e3 * (self.rel[b][0] - self.rel[a][-1])
        return None


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(c - h), float(c + h))


def bootstrap_ci(x, stat=np.mean, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def _scene(mass, kp):
    from panda_core.sim import SimScene, variants
    s = SimScene()
    variants.set_object_mass(s, mass)
    variants.set_gripper_gain(s, kp)
    return s


def grip_target(ctl, force_N, kp_cal):
    """Closing target that gives about force_N total normal force on the held object: the
    position servo pushes with kp (q_finger - target). Uses proprioception only."""
    return float(np.clip(ctl.robot.finger() - force_N / kp_cal, 0.0, 0.04))


# --- grip-tune -------------------------------------------------------------------------------
def _tune_task(args):
    from panda_core.eval import a4
    seed, mass, force = args
    s = _scene(mass, KP)
    meter = GripMeter(s)

    def setup(c):
        c.after_lift = lambda ctl: grip_target(ctl, force, KP)
        c.tick_hooks.append(meter)
    try:
        r = a4.run_one(s, seed, "pose_gt", setup=setup)
    finally:
        s.close()
    return dict(seed=seed, mass_kg=mass, force_target_N=force, pnp_success=r["pnp_success"],
                grasp_success=r["grasp_success"], held_at_release=r["held_at_release"],
                failures=r["failures"], force_transport_N=meter.mean_force("TRANSPORT"),
                force_lift_N=meter.mean_force("LIFT_SETTLE"), force_place_N=meter.mean_force("PLACE"),
                slide_transport_mm=meter.slide_mm("LIFT_SETTLE", "PLACE_GUARDED"))


def grip_tune(args):
    seeds = list(range(args.start, args.start + args.seeds))
    run_dir = create_run("b1_grip_tune", {"script": "scripts/b1_mass_eval.py grip-tune", "seeds": seeds,
                                          "masses_kg": TUNE_MASSES, "forces_N": TUNE_FORCES, "gripper_kp": KP})
    t0 = time.perf_counter()
    tasks = [(s, m, f) for m in TUNE_MASSES for f in TUNE_FORCES for s in seeds]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_tune_task, tasks, chunksize=4)
    rows.sort(key=lambda r: (r["mass_kg"], r["force_target_N"], r["seed"]))
    table, n_min = {}, {}
    for m in TUNE_MASSES:
        for f in TUNE_FORCES:
            rs = [r for r in rows if r["mass_kg"] == m and r["force_target_N"] == f]
            ft = [r["force_transport_N"] for r in rs if r["force_transport_N"] is not None]
            table[f"{m:.2f}/{f:.0f}"] = dict(pnp=sum(r["pnp_success"] for r in rs), n=len(rs),
                                             force_transport_N_median=float(np.median(ft)) if ft else None)
        ok = [f for f in TUNE_FORCES if all(r["pnp_success"] for r in rows
                                           if r["mass_kg"] == m and r["force_target_N"] == f)]
        n_min[f"{m:.2f}"] = min(ok) if ok else None
    # N_min(m): the smallest target with every tuning seed placed; linear fit through them
    pts = [(float(k), v) for k, v in n_min.items() if v is not None]
    fit = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1).tolist() if len(pts) >= 2 else None
    # kp actually seen: measured transport force against commanded squeeze
    write_metrics(run_dir, {"table": table, "n_min_N": n_min, "n_min_fit_slope_intercept": fit,
                            "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in table.items():
        print(k, v)
    print("N_min", n_min, "fit", fit)


# --- estimate --------------------------------------------------------------------------------
TARE_S = 0.5
LIFT_FROM = 0.5           # moving probes use the second half of LIFT (object clear of the table)
ESTIMATORS = ["hold", "hold_tare", "lift_raw", "lift_comp", "lift_comp_tare", "lift_comp_D+20%"]
# D+20%: the damping drifted after calibration, so it keeps lift_comp's calibration
CAL_OF = {"lift_comp_D+20%": "lift_comp"}
SPEED_RANGE = (0.05, 0.20)   # m/s, --vary-speed: v_near per seed (descend, lift, place)


def seed_speed(seed):
    return float(np.random.default_rng([seed, 0x5EED]).uniform(*SPEED_RANGE))


def _est_task(args):
    seed, vary_speed = args
    import dataclasses
    from panda_core.estimation import MassProbe
    from panda_core.eval import a4
    from panda_core.grasp import GraspConfig
    from panda_core.sim import variants
    mass = variants.sample_mass(seed, *MASS_RANGE)
    s = _scene(mass, KP)
    probe = MassProbe(record_all=True)

    def setup(c):
        c.tick_hooks.append(probe)
    try:
        cfg = dataclasses.replace(GraspConfig(), tare_s=TARE_S)
        if vary_speed:
            cfg = dataclasses.replace(cfg, v_near=seed_speed(seed))
        r = a4.run_one(s, seed, "pose_gt", cfg=cfg, setup=setup)
    finally:
        s.close()
    log = {k: [(t, np.asarray(q).tolist(), np.asarray(tau).tolist()) for t, q, tau in v]
           for k, v in probe.log.items()}
    return dict(seed=seed, mass_kg=mass, pnp_success=r["pnp_success"], attempts=r["attempts"], log=log,
                v_near=cfg.v_near)


def _noisy(rec, sigma, bias_sigma):
    """The record's exact tau_ext with the condition's sensor noise: one bias per run for all
    states, white noise per sample; seeded by seed and condition."""
    rng = np.random.default_rng([rec["seed"], round(sigma * 1e4), round(bias_sigma * 1e4)])
    bias = rng.normal(0, bias_sigma, 7) if bias_sigma else np.zeros(7)
    out = {}
    for state in ("TARE", "LIFT", "LIFT_SETTLE"):
        v = rec["log"].get(state, [])
        t = np.array([x[0] for x in v])
        q = np.array([x[1] for x in v])
        tau = np.array([x[2] for x in v]).reshape(len(v), 7)
        noise = rng.normal(0, sigma, tau.shape) if sigma else 0.0
        out[state] = (t, q, tau + bias + noise)
    return out


def raw_estimates(ik, rec, sigma, bias_sigma) -> dict:
    """Uncalibrated mass fits by every estimator on one record under one noise condition."""
    from panda_core.estimation import fit_mass, moving_regression, tcp_weight_regressor
    from panda_core.sim.robot import CONTROL_DT
    d = _noisy(rec, sigma, bias_sigma)
    t, q, tau = d["LIFT_SETTLE"]
    if len(t) < 5 or len(d["LIFT"][0]) < 20:
        return {}
    h = t > 0.25
    regs_h = np.array([tcp_weight_regressor(ik, x) for x in q[h]])
    tt, qt, taut = d["TARE"]
    tare = taut[tt > 0.25].mean(0) if (tt > 0.25).any() else np.zeros(7)
    out = {"hold": fit_mass(tau[h], regs_h)[0], "hold_tare": fit_mass(tau[h] - tare, regs_h)[0]}
    tl, ql, taul = d["LIFT"]
    n = len(tl)
    sl = slice(int(LIFT_FROM * n) + 3, n - 3)          # the ends of a finite difference are poor
    regs_static = np.array([tcp_weight_regressor(ik, x) for x in ql[sl]])
    out["lift_raw"] = fit_mass(taul[sl], regs_static)[0]
    for name, ds, sub in (("lift_comp", 1.0, 0), ("lift_comp_tare", 1.0, 1), ("lift_comp_D+20%", 1.2, 0)):
        tc, rg = moving_regression(ik, ql, taul - (tare if sub else 0), CONTROL_DT, ds)
        out[name] = fit_mass(tc[sl], rg[sl])[0]
    return out


def _raw_task(args):
    rec, conditions = args
    from panda_core.control import ArmIK
    from panda_core.sim import SimScene
    s = SimScene()
    ik = ArmIK(s.model)
    s.close()
    return {label: raw_estimates(ik, rec, sg, b) for label, sg, b in conditions}


def estimate(args):
    seeds = list(range(args.start, args.start + args.seeds))
    run_dir = create_run(f"b1_mass_estimate_s{args.start}" + ("_speed" if args.vary_speed else ""), {
        "vary_speed": args.vary_speed, "speed_range_m_s": SPEED_RANGE,
        "script": "scripts/b1_mass_eval.py estimate", "seeds": seeds, "mass_range_kg": MASS_RANGE,
        "conditions": CONDITIONS, "estimators": ESTIMATORS, "gripper_kp": KP, "tare_s": TARE_S,
        "hold_probe": "LIFT_SETTLE after 0.25 s", "lift_probe_from": LIFT_FROM,
        "calibration_from": args.cal})
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        recs = pool.map(_est_task, [(s_, args.vary_speed) for s_ in seeds], chunksize=2)
        raws = pool.map(_raw_task, [(r, CONDITIONS) for r in recs], chunksize=2)
    # calibration per estimator, m = scale * fit + offset, on noise-free tuning seeds or from --cal
    if args.cal:
        cal = json.loads((Path(args.cal) / "metrics.json").read_text())["calibration"]
    else:
        cal = {}
        for e in ESTIMATORS:
            if e in CAL_OF:
                continue
            xs = [(rw["clean"][e], r["mass_kg"]) for r, rw in zip(recs, raws) if rw["clean"]]
            scale, offset = np.polyfit([x[0] for x in xs], [x[1] for x in xs], 1)
            cal[e] = {"scale": float(scale), "offset": float(offset)}
        cal["fitted_on"] = seeds
    train_mean = float(np.mean(MASS_RANGE))     # mean of the (uniform) mass distribution
    rows, summary = [], {}
    for label, _, _ in CONDITIONS:
        for e in ESTIMATORS:
            cr = []
            for r, rw in zip(recs, raws):
                if not rw[label]:
                    continue
                c = cal[CAL_OF.get(e, e)]
                m_hat = c["scale"] * rw[label][e] + c["offset"]
                cr.append(dict(seed=r["seed"], condition=label, estimator=e, mass_kg=r["mass_kg"], v_near=r["v_near"],
                               mass_hat_kg=m_hat, err_kg=m_hat - r["mass_kg"], pnp_success=r["pnp_success"]))
            rows += cr
            err = [abs(x["err_kg"]) for x in cr]
            base = [abs(train_mean - x["mass_kg"]) for x in cr]
            pairs = {}
            for a in range(len(cr)):
                for b_ in range(a + 1, len(cr)):
                    dm = abs(cr[a]["mass_kg"] - cr[b_]["mass_kg"])
                    ok = np.sign(cr[a]["mass_hat_kg"] - cr[b_]["mass_hat_kg"]) == np.sign(cr[a]["mass_kg"] - cr[b_]["mass_kg"])
                    for edge in (0.005, 0.01, 0.02, 0.05, 0.1):
                        if dm < edge:
                            pairs.setdefault(edge, []).append(bool(ok))
                            break
            rel = [abs(x["err_kg"]) / x["mass_kg"] for x in cr]
            summary[f"{label}/{e}"] = dict(
                n=len(err), mae_kg=float(np.mean(err)), mae_ci95=bootstrap_ci(err),
                baseline_mae_kg=float(np.mean(base)), baseline_mae_ci95=bootstrap_ci(base),
                bias_kg=float(np.mean([x["err_kg"] for x in cr])), max_abs_err_kg=float(np.max(err)),
                rel_err_median=float(np.median(rel)), rel_err_p95=float(np.percentile(rel, 95)),
                ordered_correctly_by_dm={f"<{k * 1e3:.0f} g": dict(n=len(v), rate=float(np.mean(v)))
                                         for k, v in sorted(pairs.items())})
    write_metrics(run_dir, {"calibration": cal, "summary": summary,
                            "hold_failed": [r["seed"] for r, rw in zip(recs, raws) if not rw["clean"]],
                            "baseline": f"always {train_mean:.3f} kg", "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in summary.items():
        o = v["ordered_correctly_by_dm"]
        print(f"{k:28s} MAE {1e3 * v['mae_kg']:7.1f} g [{1e3 * v['mae_ci95'][0]:.1f},{1e3 * v['mae_ci95'][1]:.1f}]"
              f"  base {1e3 * v['baseline_mae_kg']:.0f} g  bias {1e3 * v['bias_kg']:+.1f}  max {1e3 * v['max_abs_err_kg']:.0f}"
              f"  rel p95 {v['rel_err_p95']:.2f}  ordered<20g {o.get('<20 g', {}).get('rate', float('nan')):.2f}"
              f"  <100g {o.get('<100 g', {}).get('rate', float('nan')):.2f}")


# --- grasp -----------------------------------------------------------------------------------
STRATEGIES = ["fixed_a4", "fixed_max", "estimate", "oracle"]


def _grasp_task(args):
    from panda_core.estimation import MassProbe, TorqueNoise
    from panda_core.eval import a4
    from panda_core.sim import variants
    seed, strategy, cal, fit = args
    label, sg, b = next(c for c in CONDITIONS if c[0] == GRASP_CONDITION)
    mass = variants.sample_mass(seed, *MASS_RANGE)
    s = _scene(mass, KP_A4 if strategy == "fixed_a4" else KP)
    meter = GripMeter(s)
    probe = MassProbe(scale=cal["scale"], offset=cal["offset"])
    chosen = {}

    def after_lift(ctl):
        est = probe.estimate()
        m_used = mass if strategy == "oracle" else (est.mean if est is not None else MASS_RANGE[1])
        force = SAFETY * max(fit[0] * m_used + fit[1], 0.0)
        chosen.update(mass_used_kg=m_used, force_target_N=force)
        return grip_target(ctl, force, KP)

    def setup(c):
        c.robot.torque_noise = TorqueNoise(sg, b, seed=seed)
        c.tick_hooks += [probe, meter]
        if strategy in ("estimate", "oracle"):
            c.after_lift = after_lift
    try:
        r = a4.run_one(s, seed, "pose_gt", setup=setup)
    finally:
        s.close()
    est = probe.estimate()
    return dict(seed=seed, strategy=strategy, mass_kg=mass, mass_hat_kg=est.mean if est else None,
                pnp_success=r["pnp_success"], grasp_success=r["grasp_success"],
                held_at_release=r["held_at_release"], failures=r["failures"], attempts=r["attempts"],
                place_err_mm=r["place_err_mm"], force_lift_N=meter.mean_force("LIFT_SETTLE"),
                force_transport_N=meter.mean_force("TRANSPORT"), force_place_N=meter.mean_force("PLACE"),
                slide_transport_mm=meter.slide_mm("LIFT_SETTLE", "PLACE_GUARDED"), **chosen)


def grasp(args):
    seeds = list(range(args.start, args.start + args.seeds))
    tune = json.loads((Path(args.tune) / "metrics.json").read_text())
    cal = json.loads((Path(args.cal) / "metrics.json").read_text())["calibration"]
    cal = cal.get("hold", cal)          # the hold estimator's calibration
    fit = tune["n_min_fit_slope_intercept"]
    run_dir = create_run(f"b1_mass_grasp_s{args.start}", {
        "script": "scripts/b1_mass_eval.py grasp", "seeds": seeds, "mass_range_kg": MASS_RANGE,
        "strategies": STRATEGIES, "condition": GRASP_CONDITION, "safety": SAFETY,
        "n_min_fit_from": args.tune, "n_min_fit": fit, "calibration_from": args.cal, "calibration": cal,
        "gripper_kp": KP, "gripper_kp_a4": KP_A4})
    t0 = time.perf_counter()
    tasks = [(s, st, cal, fit) for st in STRATEGIES for s in seeds]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_grasp_task, tasks, chunksize=4)
    rows.sort(key=lambda r: (r["strategy"], r["seed"]))
    summary = {}
    for st in STRATEGIES:
        for band, (lo, hi) in {"all": (0, 9), "<0.4kg": (0, 0.4), ">=0.4kg": (0.4, 9)}.items():
            rs = [r for r in rows if r["strategy"] == st and lo <= r["mass_kg"] < hi]
            k = sum(r["pnp_success"] for r in rs)
            # grip force once the transport target is reached: TRANSPORT itself ramps from the
            # lift grip to the target, so its mean understates the difference
            ft = [r["force_place_N"] for r in rs if r["force_place_N"] is not None]
            sl = [r["slide_transport_mm"] for r in rs if r["slide_transport_mm"] is not None]
            summary[f"{st}/{band}"] = dict(
                n=len(rs), pnp_success=k, pnp_ci95=wilson(k, len(rs)),
                force_place_N_mean=float(np.mean(ft)) if ft else None,
                force_place_ci95=bootstrap_ci(ft) if len(ft) > 1 else None,
                slide_transport_mm_median=float(np.median(sl)) if sl else None,
                slide_transport_mm_max=float(np.max(sl)) if sl else None)
    write_metrics(run_dir, {"summary": summary, "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in summary.items():
        print(f"{k:22s}", v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grip-tune", "estimate", "grasp"])
    ap.add_argument("--start", type=int, default=7000)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--tune", default=None)
    ap.add_argument("--cal", default=None)
    ap.add_argument("--vary-speed", action="store_true")
    args = ap.parse_args()
    if args.seeds is None:
        args.seeds = 20 if args.cmd == "grip-tune" else 100
    {"grip-tune": grip_tune, "estimate": estimate, "grasp": grasp}[args.cmd](args)


if __name__ == "__main__":
    main()
