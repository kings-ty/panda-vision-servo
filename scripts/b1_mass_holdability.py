"""B1 stage 1 pre-check: up to which mass does the default grasp lift, carry and place the object?
(docs/track-b/B1.md)

    python scripts/b1_mass_holdability.py [--masses 0.05,0.1,...] [--start 1000] [--seeds 20]

pose_gt (isolates the grasp from perception), default GraspConfig, noslip as in A4.
Per run it also logs the robot-object normal force while the object hangs (LIFT_SETTLE) and how
far the object slides down the fingers between closing and the start of guarded placing.
"""
import argparse
import multiprocessing as mp
import time

import numpy as np

from panda_core.runs import create_run, write_metrics, write_rows

MASSES = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00]


def _task(args):
    seed, mass, kp = args
    import mujoco
    from panda_core.eval import a4
    from panda_core.grasp import machine
    from panda_core.sim import SimScene, variants
    scene = SimScene()
    variants.set_object_mass(scene, mass)
    if kp is not None:
        variants.set_gripper_gain(scene, kp)
    m, d = scene.model, scene.data
    fingers = {m.body("left_finger").id, m.body("right_finger").id}
    f6 = np.zeros(6)
    log = {"hold_N": [], "rel_z": {}}
    orig_step = machine.PoseGrasp.step

    def step(self):
        ok = orig_step(self)
        st = self.state
        hand = d.xpos[m.body("hand").id]
        rel = float(d.xpos[scene.object_body][2] - hand[2])      # object height in the hand
        log["rel_z"].setdefault(st, rel)
        log["rel_z"][st + "_last"] = rel
        if st == "LIFT_SETTLE":
            f = 0.0
            for i, c in enumerate(d.contact[:d.ncon]):
                bs = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
                if scene.object_body in bs and bs & fingers:
                    mujoco.mj_contactForce(m, d, i, f6)
                    f += abs(f6[0])
            log["hold_N"].append(f)
        return ok

    machine.PoseGrasp.step = step
    try:
        r = a4.run_one(scene, seed, "pose_gt")
    finally:
        machine.PoseGrasp.step = orig_step
        scene.close()
    rz = log["rel_z"]
    # Slide over lift and transport only: during contact placing the fingers also slide down a
    # resting object until the torque change trips the stop, which is not slip in the hand.
    slide = None
    if "SETTLE" in rz and "PLACE_GUARDED" in rz:
        slide = 1e3 * (rz["SETTLE_last"] - rz["PLACE_GUARDED"])    # + = slid down in the hand
    return dict(seed=seed, mass_kg=mass, gripper_kp=kp, final_state=r["final_state"], failures=r["failures"],
                attempts=r["attempts"], grasp_success=r["grasp_success"], pnp_success=r["pnp_success"],
                place_err_mm=r["place_err_mm"], held_after_lift=r["held_after_lift"],
                lift_dz_mm=r["lift_dz_mm"], rotation_in_grip_deg=r["rotation_in_grip_deg"],
                slide_lift_transport_mm=slide,
                hold_normal_N=float(np.mean(log["hold_N"])) if log["hold_N"] else None,
                sim_unstable=r["sim_unstable"])


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(c - h), float(c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masses", default=",".join(map(str, MASSES)))
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--name", default="b1_mass_holdability")
    ap.add_argument("--gripper-kp", type=float, default=None, help="default: as loaded (350)")
    args = ap.parse_args()
    masses = [float(x) for x in args.masses.split(",")]
    seeds = list(range(args.start, args.start + args.seeds))
    from panda_core.eval import a4
    from panda_core.grasp import GraspConfig
    run_dir = create_run(args.name, {"script": "scripts/b1_mass_holdability.py", "seeds": seeds,
                                     "masses_kg": masses, "method": "pose_gt", "gripper_kp": args.gripper_kp,
                                     "grasp_config": GraspConfig().to_dict(),
                                     "noslip_iterations": a4.NOSLIP})
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_task, [(s, mm, args.gripper_kp) for mm in masses for s in seeds], chunksize=4)
    rows.sort(key=lambda r: (r["mass_kg"], r["seed"]))
    summary = {}
    for mm in masses:
        rs = [r for r in rows if r["mass_kg"] == mm]
        k = sum(r["pnp_success"] for r in rs)
        sl = [r["slide_lift_transport_mm"] for r in rs if r["slide_lift_transport_mm"] is not None]
        hn = [r["hold_normal_N"] for r in rs if r["hold_normal_N"] is not None]
        fails = {}
        for r in rs:
            for f in filter(None, r["failures"].split("|")):
                fails[f] = fails.get(f, 0) + 1
        summary[f"{mm:.2f}"] = dict(n=len(rs), pnp_success=k, pnp_ci95=wilson(k, len(rs)),
                                    grasp_success=sum(r["grasp_success"] for r in rs),
                                    slide_mm_median=float(np.median(sl)) if sl else None,
                                    slide_mm_max=float(np.max(sl)) if sl else None,
                                    hold_normal_N_median=float(np.median(hn)) if hn else None,
                                    failures=fails)
    write_metrics(run_dir, {"summary": summary, "wall_s": time.perf_counter() - t0})
    write_rows(run_dir, rows)
    print(run_dir)
    for mm, s in summary.items():
        print(f"{mm} kg: pnp {s['pnp_success']}/{s['n']} grasp {s['grasp_success']} "
              f"slide med {s['slide_mm_median']} max {s['slide_mm_max']} "
              f"hold N {s['hold_normal_N_median']} fails {s['failures']}")


if __name__ == "__main__":
    main()
