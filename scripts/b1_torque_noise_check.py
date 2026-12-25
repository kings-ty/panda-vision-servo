"""B1 pre-check: does the A4 contact-stop margin survive noise on tau_ext? (docs/track-b/B1.md)

    python scripts/b1_torque_noise_check.py [--start 1000] [--seeds 100] [--workers 7]

Noise model: i.i.d. Gaussian per joint per control tick, added to SimRobot.external_torque(),
which the grasp machine reads only in PLACE_GUARDED. No filter. The controller is unchanged.
Per run it logs the noise-free signal too, so jitter before the object first touches the table is
measured on both. A false early stop is a contact event before any object-table contact.
"""
import argparse
import multiprocessing as mp
import time

import numpy as np

from panda_core.runs import create_run, write_metrics, write_rows

SIGMAS = [0.0, 0.05, 0.10, 0.15, 0.20]          # Nm
METHODS = ["pose_gt", "pose_perception"]
_EST = None


def _task(args):
    global _EST
    seed, sigma, method = args
    import mujoco
    from panda_core.eval import a4
    from panda_core.sim import SimScene
    from panda_core.sim import robot as R
    if method == "pose_perception" and _EST is None:
        from panda_core.perception.model import load_reference
        from panda_core.perception.pose import PoseConfig, PoseEstimator
        c = PoseConfig()
        _EST = PoseEstimator(c, load_reference(c.reference, rest=c.rest))
    # pool workers are reused: always patch over the original, never over an earlier patch
    orig = R.SimRobot.__dict__.get("_b1_orig") or R.SimRobot.external_torque
    R.SimRobot._b1_orig = orig
    rng = np.random.default_rng([seed, round(sigma * 1e4)])
    log = []

    def noisy(self):
        clean = orig(self)
        s = self._s
        m, d = s.model, s.data
        ft, f6 = 0.0, np.zeros(6)
        for i, c in enumerate(d.contact[:d.ncon]):
            g = {c.geom1, c.geom2}
            if s.floor_geom in g and any(m.geom_bodyid[k] == s.object_body for k in g):
                mujoco.mj_contactForce(m, d, i, f6)
                ft += abs(f6[0])
        noise = rng.normal(0.0, sigma, clean.shape) if sigma else 0.0
        log.append((float(d.time), clean, clean + noise, ft))
        return clean + noise

    R.SimRobot.external_torque = noisy
    scene = SimScene()
    try:
        row = a4.run_one(scene, seed, method, _EST)
    finally:
        scene.close()
        R.SimRobot.external_torque = orig
    t = np.array([x[0] for x in log])
    clean = np.array([x[1] for x in log])
    noisy_ = np.array([x[2] for x in log])
    ft = np.array([x[3] for x in log])
    out = dict(seed=seed, sigma=sigma, method=method, pnp_success=row["pnp_success"],
               place_err_mm=row["place_err_mm"], table_force_place_N=row["table_force_place_N"],
               guarded_samples=len(t))
    if len(t) == 0:                        # never reached PLACE_GUARDED
        return out
    ref = t < t[0] + 0.2                   # the machine's reference window
    n_ref = int(ref.sum())
    touch = np.flatnonzero(ft > 0)
    i_touch = int(touch[0]) if len(touch) else len(t)
    dev_c = np.abs(clean - clean[n_ref - 1]).max(1)
    dev_n = np.abs(noisy_ - noisy_[n_ref - 1]).max(1)
    pre = slice(n_ref, i_touch)
    out.update(false_early_stop=bool(i_touch >= len(t)),
               jitter_clean_max_Nm=float(dev_c[pre].max()) if i_touch > n_ref else None,
               jitter_noisy_max_Nm=float(dev_n[pre].max()) if i_touch > n_ref else None,
               stop_after_touch_s=float(t[-1] - t[i_touch]) if i_touch < len(t) else None)
    return out


def summarise(rows):
    out = {}
    for method in METHODS:
        for sigma in SIGMAS:
            rs = [r for r in rows if r["method"] == method and r["sigma"] == sigma]
            g = [r for r in rs if "false_early_stop" in r]
            jc = [r["jitter_clean_max_Nm"] for r in g if r["jitter_clean_max_Nm"] is not None]
            jn = [r["jitter_noisy_max_Nm"] for r in g if r["jitter_noisy_max_Nm"] is not None]
            lat = [r["stop_after_touch_s"] for r in g if r["stop_after_touch_s"] is not None]
            out[f"{method}/sigma{sigma:.2f}"] = dict(
                n=len(rs), reached_guard=len(g), pnp_success=sum(r["pnp_success"] for r in rs),
                false_early_stop=sum(r["false_early_stop"] for r in g),
                jitter_clean_max_Nm=max(jc), jitter_noisy_max_Nm=max(jn),
                jitter_noisy_p95_Nm=float(np.percentile(jn, 95)),
                stop_after_touch_median_s=float(np.median(lat)) if lat else None,
                table_force_place_N_max=max(r["table_force_place_N"] for r in rs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    from panda_core.eval import a4
    from panda_core.grasp import GraspConfig
    run_dir = create_run("b1_torque_noise_check", {
        "script": "scripts/b1_torque_noise_check.py", "seeds": seeds, "sigmas_Nm": SIGMAS,
        "methods": METHODS, "noise": "iid gaussian per joint per control tick on external_torque()",
        "contact_torque_Nm": GraspConfig().contact_torque, "noslip_iterations": a4.NOSLIP})
    t0 = time.perf_counter()
    tasks = [(s, g, m) for m in METHODS for g in SIGMAS for s in seeds]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_task, tasks, chunksize=10)
    rows.sort(key=lambda r: (r["method"], r["sigma"], r["seed"]))
    summary = summarise(rows)
    write_metrics(run_dir, {"summary": summary, "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir)
    for k, s in summary.items():
        print(f"{k:28s} pnp {s['pnp_success']}/{s['n']} false-stop {s['false_early_stop']} "
              f"jitter clean {s['jitter_clean_max_Nm']:.2f} noisy max {s['jitter_noisy_max_Nm']:.2f} "
              f"p95 {s['jitter_noisy_p95_Nm']:.2f}")


if __name__ == "__main__":
    main()
