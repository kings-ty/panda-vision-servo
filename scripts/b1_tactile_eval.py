"""B1 stage 3: tactile slip probe, friction estimate and grip (docs/track-b/B1.md, stage 3).

    python scripts/b1_tactile_eval.py tune                    # seeds 7000-7019, sigma 0.1 N
    python scripts/b1_tactile_eval.py eval --probe <tune run> # seeds 8000-8019
    python scripts/b1_tactile_eval.py tune --round 4          # stage 3b probe
    python scripts/b1_tactile_eval.py eval --probe <r4 run> --seed0 8020

Per run: pose_gt, kp 1400 gripper, elliptic cone + noslip 5 (set after reset), finger-object
friction mu from the grid, mass from stage 1's stream, torque noise sigma 0.10 Nm.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_mass_eval import (CONDITIONS, GRASP_CONDITION, KP, MASS_RANGE, SAFETY, GripMeter,  # noqa: E402
                          bootstrap_ci, grip_target, wilson)

from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

MUS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
MU_BASELINE = float(np.mean(MUS))             # always-mean estimate, 0.6
TUNE_RUN = "runs/2026-12-27_b1_grip_retune_elliptic"
CAL_RUN = "runs/2026-12-25_b1_mass_estimate_s7000"
TUNE_GRID = [dict(drop_abs_N=a, smooth_n=n) for a in (0.1, 0.2, 0.4) for n in (5, 10)]
# round 2 (B1.md): the same grid with the plausibility gate mu_min = 0.1
TUNE_GRID_R2 = [dict(g, mu_min=0.1) for g in TUNE_GRID]
# round 3 (B1.md): no gate; skip the probe for objects lighter than w_min_N (torque estimate)
TUNE_GRID_R3 = [dict(drop_abs_N=a, smooth_n=n, w_min_N=w) for a in (0.1, 0.2) for n in (5, 10) for w in (1.0, 2.0)]
# stage 3b (B1.md): weight-scaled ramp from a lower start, pad lift-off detection, ramped re-grip
B_FIXED = dict(drop_abs_N=0.2, smooth_n=5, w_min_N=1.0, start_mu=0.15, settle_s=0.2)
TUNE_GRID_R4 = [dict(B_FIXED, rate_per_W=k, regrip_N_s=u, lift_frac=lf)
                for k in (2.0, 4.0) for u in (300.0, 1000.0) for lf in (0.3, 0.5)]
GRIDS = {1: TUNE_GRID, 2: TUNE_GRID_R2, 3: TUNE_GRID_R3, 4: TUNE_GRID_R4}
TUNE_SIGMA = 0.1
EVAL_SIGMAS = [0.0, 0.1, 0.3]
STRATEGIES = ["fixed_max", "estimate", "tactile", "oracle_mu"]
V_SLIP = 1e-3            # true slip: object-pad speed above 1 mm/s ...
N_SLIP = 5               # ... for 5 ticks (50 ms)


def _task(args):
    import mujoco
    from panda_core.estimation import MassProbe, TorqueNoise
    from panda_core.estimation.friction import SlipProbe, TactileNoise
    from panda_core.eval import a4
    from panda_core.sim import SimScene, variants
    seed, mu, strategy, sigma, pp, fit, cal = args
    _, sg, b = next(c for c in CONDITIONS if c[0] == GRASP_CONDITION)
    mass = variants.sample_mass(seed, *MASS_RANGE)
    s = SimScene()
    variants.set_object_mass(s, mass)
    variants.set_gripper_gain(s, KP)
    variants.set_grip_friction(s, mu)
    meter = GripMeter(s)
    slipm = PadSlipMeter(s)
    mprobe = MassProbe(scale=cal["scale"], offset=cal["offset"])
    probe = None
    if strategy == "tactile":
        def weight():
            e = mprobe.estimate()
            return None if e is None else 9.81 * e.mean
        probe = SlipProbe(kp=KP, weight_N=weight, **pp)
    chosen = {}

    def after_lift(ctl):
        if strategy == "fixed_max":
            return 0.0
        est = mprobe.estimate()
        m_hat = est.mean if est is not None else MASS_RANGE[1]
        if strategy == "tactile" and probe.reason == "skipped_light":
            chosen.update(mass_used_kg=m_hat, mu_used=None, force_target_N=None, skipped=True)
            return 0.0                                 # light: squeeze fully, nothing to lose
        if strategy == "estimate":
            m_used, mu_used = m_hat, 1.0
        elif strategy == "tactile":
            m_used, mu_used = m_hat, (probe.mu_hat if probe.mu_hat else 1.0)
        else:                                          # oracle_mu
            m_used, mu_used = mass, mu
        mu_used = max(mu_used, 1e-3)
        force = SAFETY * max(fit[0] * m_used + fit[1], 0.0) / mu_used
        chosen.update(mass_used_kg=m_used, mu_used=mu_used, force_target_N=force)
        return grip_target(ctl, force, KP)

    def setup(c):
        s.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        c.robot.torque_noise = TorqueNoise(sg, b, seed=seed)
        c.robot.tactile_noise = TactileNoise(sigma, seed=seed)
        c.tick_hooks += [mprobe, meter, slipm]
        c.after_lift = after_lift
        if probe is not None:
            c.probe = probe
    try:
        r = a4.run_one(s, seed, "pose_gt", setup=setup)
    finally:
        s.close()
    row = dict(seed=seed, mu=mu, strategy=strategy, sigma_N=sigma, mass_kg=mass,
               pnp_success=r["pnp_success"], held_at_release=bool(r["held_at_release"]),
               failures=r["failures"], attempts=r["attempts"], final_state=r["final_state"],
               sim_unstable=r["sim_unstable"], force_place_N=meter.mean_force("PLACE"),
               slide_transport_mm=meter.slide_mm("REGRIP" if probe else "LIFT_SETTLE", "PLACE_GUARDED"),
               **chosen)
    if probe is not None:
        rel, fnp = meter.rel.get("PROBE", []), meter.by_state.get("PROBE", [])
        reg = meter.by_state.get("REGRIP", [])
        held0 = bool(fnp) and fnp[0] > 0
        t_true = None
        v = slipm.speeds
        for i in range(len(v) - N_SLIP + 1):
            if all(x > V_SLIP for x in v[i:i + N_SLIP]):
                t_true = 0.01 * (i + 1)
                break
        t_det = probe.t_detect - probe.t0 if probe.t_detect is not None else None
        row.update(mu_hat=probe.mu_hat, probe_reason=probe.reason, probe_rejected=probe.rejected, probe_t_detect_s=t_det,
                   probe_t_true_s=t_true,
                   probe_delay_s=(t_det - t_true) if (t_det is not None and t_true is not None) else None,
                   probe_false_pos=bool(t_det is not None and (t_true is None or t_det < t_true)),
                   probe_slide_mm=1e3 * (rel[-1] - rel[0]) if rel else None,
                   probe_s=0.01 * len(rel),
                   probe_drop=bool(held0 and reg and reg[-1] <= 0))
    return row


class PadSlipMeter:
    """Evaluation side: during PROBE, the largest tangential speed between object and pad at the
    pad contacts (m/s), per tick. Unlike the object's height in the hand, it does not count the
    object swinging about the grip axis (condim 3 has no torsional friction) as slip."""

    def __init__(self, scene):
        import mujoco
        self.mj, self.s = mujoco, scene
        m = scene.model
        self.pads = {m.geom("left_finger_pad").id, m.geom("right_finger_pad").id}
        self.jo, self.jp = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.speeds = []

    def __call__(self, ctl):
        if ctl.state != "PROBE":
            return
        m, d, mj = self.s.model, self.s.data, self.mj
        best = 0.0
        for c in d.contact[:d.ncon]:
            pad = c.geom1 if c.geom1 in self.pads else c.geom2 if c.geom2 in self.pads else None
            other = c.geom2 if pad == c.geom1 else c.geom1
            if pad is None or m.geom_bodyid[other] != self.s.object_body:
                continue
            mj.mj_jac(m, d, self.jo, None, c.pos, self.s.object_body)
            mj.mj_jac(m, d, self.jp, None, c.pos, m.geom_bodyid[pad])
            vr = (self.jo - self.jp) @ d.qvel
            n = c.frame[:3]
            best = max(best, float(np.linalg.norm(vr - (vr @ n) * n)))
        self.speeds.append(best)


def _load(path, key):
    return json.loads((Path(path) / "metrics.json").read_text())[key]


def _common():
    fit = _load(TUNE_RUN, "n_min_fit_slope_intercept")
    cal = _load(CAL_RUN, "calibration")
    return fit, cal.get("hold", cal)


def _mu_used(r):
    """mu_hat as scored: a skipped probe counts as the always-mean guess, no slip as 1.0."""
    if r["probe_reason"] == "skipped_light":
        return MU_BASELINE
    return r["mu_hat"] if r["mu_hat"] else 1.0


def _mu_stats(rs):
    err = [abs(_mu_used(r) - r["mu"]) for r in rs]
    base = [abs(MU_BASELINE - r["mu"]) for r in rs]
    pr = [abs(_mu_used(r) - r["mu"]) for r in rs if r["probe_reason"] != "skipped_light"]
    return dict(mae=float(np.mean(err)), mae_ci95=bootstrap_ci(err), baseline_mae=float(np.mean(base)),
                baseline_ci95=bootstrap_ci(base), probed_n=len(pr),
                probed_mae=float(np.mean(pr)) if pr else None)


def _probe_stats(rs):
    n = len(rs)
    d = [r["probe_delay_s"] for r in rs if r["probe_delay_s"] is not None]
    return dict(n=n, drops=sum(r["probe_drop"] for r in rs), drop_ci95=wilson(sum(r["probe_drop"] for r in rs), n),
                false_pos=sum(r["probe_false_pos"] for r in rs),
                no_slip=sum(r["probe_reason"] == "no_slip" for r in rs),
                skipped=sum(r["probe_reason"] == "skipped_light" for r in rs),
                delay_s_median=float(np.median(d)) if d else None,
                slide_mm_median=float(np.median([r["probe_slide_mm"] for r in rs if r["probe_slide_mm"] is not None])),
                probe_s_median=float(np.median([r["probe_s"] for r in rs])))


def _band(rs, lo, hi):
    b = [r for r in rs if lo - 1e-9 <= r["mu"] <= hi + 1e-9]
    k = sum(r["pnp_success"] for r in b)
    fp = [r["force_place_N"] for r in b if r["force_place_N"] is not None]
    return dict(n=len(b), pnp=k, pnp_ci95=wilson(k, len(b)),
                force_place_N_mean=float(np.mean(fp)) if fp else None)


POOL_RETRIES = []        # per call: tasks rerun because a worker gave no result (reported in metrics)
POOL_INCIDENTS = []      # what was seen when that happened (also in metrics)
_WLOG = None             # per-worker log file, set in each worker by _init_worker


def _init_worker(log_dir):
    """Each worker logs task start/end, and faulthandler writes its Python stack there on a
    crash (SIGSEGV, SIGABRT, ...) or when the parent sends SIGUSR1 after a stall."""
    import faulthandler
    import os
    import signal
    global _WLOG
    _WLOG = open(Path(log_dir) / f"worker_{os.getpid()}.log", "a", buffering=1)
    faulthandler.enable(_WLOG, all_threads=True)
    faulthandler.register(signal.SIGUSR1, _WLOG, all_threads=True)
    _WLOG.write(f"{time.strftime('%H:%M:%S')} worker up\n")


def _indexed(it):
    i, task = it
    if _WLOG:
        _WLOG.write(f"{time.strftime('%H:%M:%S')} start {i} {task[:4]}\n")
    t = time.perf_counter()
    import os
    if os.environ.get("B1_POOL_TEST_STALL") == str(i):          # tests only: simulate a stuck task
        os.environ.pop("B1_POOL_TEST_STALL")
        time.sleep(1e6)
    row = _task(task)
    if _WLOG:
        _WLOG.write(f"{time.strftime('%H:%M:%S')} end {i} {time.perf_counter() - t:.1f}s\n")
    return i, row


def _sh(cmd, timeout=30):
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:                                      # diagnostics must not stop the run
        return f"{cmd[0]} failed: {e}"


def _diagnose(pool, log_dir, n_missing):
    """On a stall: worker pids and exit codes, the task each was on, a Python stack (SIGUSR1)
    and a native stack (macOS `sample`) of each worker still in a task, and the recent display
    on/off events (to tell a screen lock apart from other causes)."""
    import os
    import signal
    inc = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), missing=n_missing, workers=[])
    for w in list(pool._pool):
        lines = []
        f = Path(log_dir) / f"worker_{w.pid}.log"
        if f.exists():
            lines = [x for x in f.read_text().splitlines() if " start " in x or " end " in x]
        busy = bool(lines) and " start " in lines[-1]
        inc["workers"].append(dict(pid=w.pid, alive=w.is_alive(), exitcode=w.exitcode,
                                   last=lines[-1] if lines else None, busy=busy))
        if w.is_alive() and busy:
            os.kill(w.pid, signal.SIGUSR1)
            (Path(log_dir) / f"sample_{w.pid}.txt").write_text(_sh(["sample", str(w.pid), "3"]))
    disp = [x for x in _sh(["pmset", "-g", "log"], 120).splitlines() if "Display is turned" in x or " Sleep " in x]
    inc["display_events_last"] = disp[-6:]
    time.sleep(1)                                              # let the SIGUSR1 dumps land
    POOL_INCIDENTS.append(inc)
    (Path(log_dir) / "incidents.json").write_text(json.dumps(POOL_INCIDENTS, indent=1))
    print("pool stall:", json.dumps(inc, indent=1), flush=True)


def _pool(tasks, workers, log_dir=None, timeout_s=900):
    """pool.map waits forever if a worker stops mid-task (seen once, 2026-12-28: one worker sat at
    2.5 s CPU while the others finished). Here a result gap longer than timeout_s is diagnosed
    (_diagnose), the pool is stopped, and the missing tasks run again in a fresh pool. Tasks are
    seeded, so a rerun gives the same row. Worker logs are kept only if something went wrong."""
    import shutil
    log_dir = Path(log_dir) if log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
    out, todo = {}, list(enumerate(tasks))
    for _ in range(3):
        if not todo:
            break
        pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker if log_dir else None,
                                            initargs=(str(log_dir),) if log_dir else ())
        it = pool.imap_unordered(_indexed, todo, chunksize=1)
        import os
        os.environ.pop("B1_POOL_TEST_STALL", None)              # workers have it; reruns must not
        try:
            for _ in range(len(todo)):
                i, row = it.next(timeout=timeout_s)
                out[i] = row
        except mp.TimeoutError:
            if log_dir:
                _diagnose(pool, log_dir, len(todo) - sum(1 for i, _ in todo if i in out))
        finally:
            pool.terminate()
            pool.join()
        todo = [(i, t) for i, t in enumerate(tasks) if i not in out]
        if todo:
            POOL_RETRIES.append(len(todo))
            print(f"pool: {len(todo)} task(s) without a result, rerunning", flush=True)
    if log_dir and not POOL_INCIDENTS:
        shutil.rmtree(log_dir)
    if todo:
        raise RuntimeError(f"{len(todo)} task(s) never returned: {[t[1][:4] for t in todo]}")
    return [out[i] for i in range(len(tasks))]


def tune(args):
    fit, cal = _common()
    seeds = list(range(7000, 7000 + args.seeds))
    grid = GRIDS[args.round]
    run_dir = create_run("b1_tactile_tune" + (f"_r{args.round}" if args.round > 1 else ""), {
        "script": "scripts/b1_tactile_eval.py tune", "seeds": seeds, "mus": MUS, "sigma_N": TUNE_SIGMA,
        "grid": grid, "round": args.round, "fixed": {"rate_N_s": 10.0, "window_s": 0.05, "drop_frac": 0.03, "safety": SAFETY},
        "rule": "lowest mu MAE with probe drops <= 5%; ties to higher pnp", "n_min_fit": fit,
        "n_min_fit_from": TUNE_RUN, "calibration": cal, "calibration_from": CAL_RUN, "gripper_kp": KP})
    t0 = time.perf_counter()
    tasks = [(sd, mu, "tactile", TUNE_SIGMA, pp, fit, cal) for pp in grid for mu in MUS for sd in seeds]
    rows = _pool(tasks, args.workers, log_dir=run_dir / "pool_logs")
    res = []
    for i, pp in enumerate(grid):
        rs = rows[i * len(MUS) * len(seeds):(i + 1) * len(MUS) * len(seeds)]
        for r in rs:
            r.update({f"pp_{k}": v for k, v in pp.items()})
        res.append(dict(params=pp, mu=_mu_stats(rs), probe=_probe_stats(rs), all=_band(rs, 0, 9)))
    ok = [x for x in res if x["probe"]["drops"] <= 0.05 * x["probe"]["n"]]
    best = min(ok, key=lambda x: (round(x["mu"]["mae"], 4), -x["all"]["pnp"]))["params"] if ok else None
    write_metrics(run_dir, {"results": res, "chosen": best, "wall_s": time.perf_counter() - t0,
                            "pool_reruns": POOL_RETRIES, "pool_incidents": POOL_INCIDENTS})
    write_rows(run_dir, rows)
    print(run_dir)
    for x in res:
        print(x["params"], "MAE %.3f" % x["mu"]["mae"], "probed MAE", x["mu"]["probed_mae"] and round(x["mu"]["probed_mae"], 3),
              "skipped", x["probe"]["skipped"], "drops", x["probe"]["drops"], "fp", x["probe"]["false_pos"],
              "no_slip", x["probe"]["no_slip"], "pnp", x["all"]["pnp"], "/", x["all"]["n"])
    print("chosen", best)


def evaluate(args):
    fit, cal = _common()
    pp = _load(args.probe, "chosen")
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    run_dir = create_run(f"b1_tactile_eval_s{args.seed0}", {
        "script": "scripts/b1_tactile_eval.py eval", "seeds": seeds, "mus": MUS, "sigmas_N": EVAL_SIGMAS,
        "strategies": STRATEGIES, "probe_params": pp, "probe_from": args.probe, "safety": SAFETY,
        "n_min_fit": fit, "n_min_fit_from": TUNE_RUN, "calibration": cal, "calibration_from": CAL_RUN,
        "gripper_kp": KP, "torque_noise": GRASP_CONDITION, "mu_baseline": MU_BASELINE,
        "true_slip": {"v_m_s": V_SLIP, "ticks": N_SLIP}})
    t0 = time.perf_counter()
    tasks = []
    for st in STRATEGIES:
        for sg in (EVAL_SIGMAS if st == "tactile" else [0.0]):      # only tactile reads the pads
            tasks += [(sd, mu, st, sg, pp, fit, cal) for mu in MUS for sd in seeds]
    rows = _pool(tasks, args.workers, log_dir=run_dir / "pool_logs")
    out = {}
    for st in STRATEGIES:
        for sg in (EVAL_SIGMAS if st == "tactile" else [0.0]):
            rs = [r for r in rows if r["strategy"] == st and r["sigma_N"] == sg]
            key = f"{st}|{sg}"
            out[key] = dict(low=_band(rs, 0.3, 0.5), high=_band(rs, 0.6, 1.0), all=_band(rs, 0, 9),
                            per_mu={f"{mu:.1f}": _band(rs, mu, mu) for mu in MUS})
            if st == "tactile":
                out[key].update(mu=_mu_stats(rs), probe=_probe_stats(rs))
    crit = {}
    fm, es = out["fixed_max|0.0"], out["estimate|0.0"]
    for sg in EVAL_SIGMAS:
        t = out[f"tactile|{sg}"]
        c1 = t["mu"]["mae"] <= 0.5 * t["mu"]["baseline_mae"] and t["mu"]["mae_ci95"][1] < t["mu"]["baseline_mae"]
        c2 = t["low"]["pnp_ci95"][0] > es["low"]["pnp_ci95"][1] and \
            t["low"]["pnp"] / t["low"]["n"] >= fm["low"]["pnp"] / fm["low"]["n"] - 0.10
        c3 = t["high"]["pnp"] / t["high"]["n"] >= fm["high"]["pnp"] / fm["high"]["n"] - 0.05 and \
            t["high"]["force_place_N_mean"] <= 0.75 * fm["high"]["force_place_N_mean"]
        c4 = t["probe"]["drops"] <= 0.05 * t["probe"]["n"]
        crit[str(sg)] = dict(c1_mu_mae=c1, c2_low_mu_success=c2, c3_high_mu_success_force=c3, c4_probe_drops=c4)
    write_metrics(run_dir, {"summary": out, "criteria": crit, "wall_s": time.perf_counter() - t0,
                            "pool_reruns": POOL_RETRIES, "pool_incidents": POOL_INCIDENTS})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, v in out.items():
        line = f"{k:16s} low {v['low']['pnp']}/{v['low']['n']} high {v['high']['pnp']}/{v['high']['n']} " \
               f"F_high {v['high']['force_place_N_mean']:.1f}N"
        if "mu" in v:
            line += f" | muMAE {v['mu']['mae']:.3f} (base {v['mu']['baseline_mae']:.3f}) drops {v['probe']['drops']} " \
                    f"fp {v['probe']['false_pos']} no_slip {v['probe']['no_slip']} delay {v['probe']['delay_s_median']}"
        print(line)
        print("   per mu:", " ".join(f"{m}:{x['pnp']}" for m, x in v["per_mu"].items()))
    print("criteria", json.dumps(crit, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "eval"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=8000, help="first evaluation seed (stage 3b: 8020)")
    ap.add_argument("--probe", default=None, help="tune run whose metrics hold 'chosen'")
    args = ap.parse_args()
    (tune if args.cmd == "tune" else evaluate)(args)


if __name__ == "__main__":
    main()
