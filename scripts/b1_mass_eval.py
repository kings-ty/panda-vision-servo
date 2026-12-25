"""B1 stage 1: mass from joint torques, and grip force set from the estimate (docs/track-b/B1.md).

    python scripts/b1_mass_eval.py grip-tune  [--start 7000 --seeds 20]   # N_min(m), tuning seeds
    python scripts/b1_mass_eval.py estimate   --start 7000|8000 [--seeds 100]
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
                force_lift_N=meter.mean_force("LIFT_SETTLE"),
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
def _est_task(seed):
    from panda_core.estimation import MassProbe
    from panda_core.eval import a4
    from panda_core.sim import variants
    mass = variants.sample_mass(seed, *MASS_RANGE)
    s = _scene(mass, KP)
    probe = MassProbe()

    def setup(c):
        c.tick_hooks.append(probe)
    try:
        r = a4.run_one(s, seed, "pose_gt", setup=setup)
    finally:
        s.close()
    return dict(seed=seed, mass_kg=mass, pnp_success=r["pnp_success"], attempts=r["attempts"],
                taus=np.array(probe.taus).tolist(), regs=np.array(probe.regs).tolist())


def apply_condition(rec, sigma, bias_sigma):
    """The record's exact tau_ext with the condition's sensor noise, seeded by seed and condition."""
    from panda_core.estimation import fit_mass
    taus, regs = np.array(rec["taus"]), np.array(rec["regs"])
    rng = np.random.default_rng([rec["seed"], round(sigma * 1e4), round(bias_sigma * 1e4)])
    bias = rng.normal(0, bias_sigma, 7) if bias_sigma else 0.0
    noise = rng.normal(0, sigma, taus.shape) if sigma else 0.0
    return fit_mass(taus + bias + noise, regs)


def estimate(args):
    seeds = list(range(args.start, args.start + args.seeds))
    run_dir = create_run(f"b1_mass_estimate_s{args.start}", {
        "script": "scripts/b1_mass_eval.py estimate", "seeds": seeds, "mass_range_kg": MASS_RANGE,
        "conditions": CONDITIONS, "gripper_kp": KP, "probe": "LIFT_SETTLE after 0.25 s",
        "calibration_from": args.cal})
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        recs = pool.map(_est_task, seeds, chunksize=2)
    # calibration m = scale * fit + offset: fitted here on tuning seeds, or read from --cal
    clean = [(apply_condition(r, 0, 0)[0], r["mass_kg"]) for r in recs if len(r["taus"]) >= 2]
    if args.cal:
        cal = json.loads((Path(args.cal) / "metrics.json").read_text())["calibration"]
    else:
        scale, offset = np.polyfit([c[0] for c in clean], [c[1] for c in clean], 1)
        cal = {"scale": float(scale), "offset": float(offset), "fitted_on": seeds}
    train_mean = float(np.mean(MASS_RANGE))     # mean of the (uniform) mass distribution
    rows, summary = [], {}
    for label, sg, b in CONDITIONS:
        err, base = [], []
        for r in recs:
            if len(r["taus"]) < 2:
                continue
            m_fit, se = apply_condition(r, sg, b)
            m_hat = cal["scale"] * m_fit + cal["offset"]
            rows.append(dict(seed=r["seed"], condition=label, mass_kg=r["mass_kg"], mass_hat_kg=m_hat,
                             se_kg=abs(cal["scale"]) * se, n_samples=len(r["taus"]),
                             err_kg=m_hat - r["mass_kg"], pnp_success=r["pnp_success"]))
            err.append(abs(m_hat - r["mass_kg"]))
            base.append(abs(train_mean - r["mass_kg"]))
        cr = [x for x in rows if x["condition"] == label]
        # distinguishability: pairs ordered correctly, by mass difference
        pairs = {}
        for i in range(len(cr)):
            for j in range(i + 1, len(cr)):
                dm = abs(cr[i]["mass_kg"] - cr[j]["mass_kg"])
                ok = np.sign(cr[i]["mass_hat_kg"] - cr[j]["mass_hat_kg"]) == np.sign(cr[i]["mass_kg"] - cr[j]["mass_kg"])
                for edge in (0.005, 0.01, 0.02, 0.05, 0.1):
                    if dm < edge:
                        pairs.setdefault(edge, []).append(bool(ok))
                        break
        rel = [abs(x["err_kg"]) / x["mass_kg"] for x in cr]
        summary[label] = dict(
            n=len(err), mae_kg=float(np.mean(err)), mae_ci95=bootstrap_ci(err),
            baseline_mae_kg=float(np.mean(base)), baseline_mae_ci95=bootstrap_ci(base),
            bias_kg=float(np.mean([x["err_kg"] for x in cr])),
            max_abs_err_kg=float(np.max(err)), rel_err_median=float(np.median(rel)),
            rel_err_p95=float(np.percentile(rel, 95)),
            ordered_correctly_by_dm={f"<{k * 1e3:.0f} g": dict(n=len(v), rate=float(np.mean(v)))
                                     for k, v in sorted(pairs.items())})
    write_metrics(run_dir, {"calibration": cal, "summary": summary,
                            "hold_failed": [r["seed"] for r in recs if len(r["taus"]) < 2],
                            "baseline": f"always {train_mean:.3f} kg", "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir, "calibration", cal)
    for k, v in summary.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "ordered_correctly_by_dm"})
        print("   ordered", v["ordered_correctly_by_dm"])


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
                force_transport_N=meter.mean_force("TRANSPORT"),
                slide_transport_mm=meter.slide_mm("LIFT_SETTLE", "PLACE_GUARDED"), **chosen)


def grasp(args):
    seeds = list(range(args.start, args.start + args.seeds))
    tune = json.loads((Path(args.tune) / "metrics.json").read_text())
    cal = json.loads((Path(args.cal) / "metrics.json").read_text())["calibration"]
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
            ft = [r["force_transport_N"] for r in rs if r["force_transport_N"] is not None]
            sl = [r["slide_transport_mm"] for r in rs if r["slide_transport_mm"] is not None]
            summary[f"{st}/{band}"] = dict(
                n=len(rs), pnp_success=k, pnp_ci95=wilson(k, len(rs)),
                force_transport_N_mean=float(np.mean(ft)) if ft else None,
                force_transport_ci95=bootstrap_ci(ft) if len(ft) > 1 else None,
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
    args = ap.parse_args()
    if args.seeds is None:
        args.seeds = 20 if args.cmd == "grip-tune" else 100
    {"grip-tune": grip_tune, "estimate": estimate, "grasp": grasp}[args.cmd](args)


if __name__ == "__main__":
    main()
