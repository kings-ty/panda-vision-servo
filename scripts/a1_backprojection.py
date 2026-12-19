"""A1 criteria 1-3 and 8 over N seeds x 3 arm poses; writes runs/<date>_a1_backprojection/.

    python scripts/a1_backprojection.py [--seeds 50]
"""
import argparse
import dataclasses
import time

import numpy as np

from panda_core import checks
from panda_core.runs import create_run, write_metrics, write_rows
from panda_core.sim import ARM_POSES, SceneConfig, SimScene

MIN_PIXELS = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--max-points", type=int, default=2000)
    args = ap.parse_args()

    cfg = SceneConfig()
    seeds = list(range(args.seeds))
    poses = list(ARM_POSES)
    scene = SimScene(cfg)
    rows, all_err, z_meds, len_meds, latencies = [], [], [], [], []
    for seed in seeds:
        for pose in poses:
            scene.reset(seed, pose)
            t0 = time.perf_counter()
            obs = scene.observe()
            latencies.append(time.perf_counter() - t0)
            mask = scene.segmentation()
            T = scene.gt_object_pose().T_world_obj
            row = dict(seed=seed, pose=pose, obj_x=T[0, 3], obj_y=T[1, 3], obj_z=T[2, 3],
                       obj_yaw_deg=np.degrees(np.arctan2(T[1, 0], T[0, 0])),
                       tilt_deg=np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))),
                       pixels=int(mask.sum()), included=bool(mask.sum() >= MIN_PIXELS))
            ez, el = checks.depth_vs_ray(scene, obs, seed=seed)
            row.update(ray_n=len(ez), depth_z_err_med_mm=np.median(ez) * 1e3,
                       depth_len_err_med_mm=np.median(el) * 1e3)
            z_meds.append(np.median(ez))
            len_meds.append(np.median(el))
            if row["included"]:
                e = checks.backprojection_errors(scene, obs, mask, args.max_points, seed)
                all_err.append(e)
                uv, _ = checks.project(obs, T[:3, 3])
                u0, v0, u1, v1 = checks.mask_bbox(mask)
                row.update(bp_n=len(e), bp_med_mm=np.median(e) * 1e3,
                           bp_p95_mm=np.percentile(e, 95) * 1e3, bp_max_mm=e.max() * 1e3,
                           origin_u=uv[0], origin_v=uv[1],
                           origin_in_bbox=bool(u0 <= uv[0] <= u1 and v0 <= uv[1] <= v1),
                           silhouette_px=checks.silhouette_offset_px(scene, obs, mask))
            rows.append(row)
        print(f"seed {seed} done", flush=True)
    scene.close()

    inc = [r for r in rows if r["included"]]
    allc = np.concatenate(all_err)
    metrics = {
        "observations": len(rows),
        "excluded_lt_200_px": len(rows) - len(inc),
        "c1_obs_median_mm_max": max(r["bp_med_mm"] for r in inc),
        "c1_all_p95_mm": float(np.percentile(allc, 95) * 1e3),
        "c1_all_max_mm": float(allc.max() * 1e3),
        "c1_points": int(len(allc)),
        "c1_pass": bool(max(r["bp_med_mm"] for r in inc) <= 1.0
                        and np.percentile(allc, 95) * 1e3 <= 3.0),
        "c2_z_err_median_mm": float(np.median(z_meds) * 1e3),
        "c2_raylength_err_median_mm": float(np.median(len_meds) * 1e3),
        "c2_pass": bool(np.median(z_meds) * 1e3 <= 0.5 and np.median(len_meds) * 1e3 > 0.5),
        "c3_origin_in_bbox": f"{sum(r['origin_in_bbox'] for r in inc)}/{len(inc)}",
        "c3_pass": all(r["origin_in_bbox"] for r in inc),
        # 3b: gated on home and pre_grasp, where the whole object is in view; lower is reported.
        "c3b_silhouette_px_max_gated": max(r["silhouette_px"] for r in inc if r["pose"] != "lower"),
        "c3b_silhouette_px_max_lower": max(r["silhouette_px"] for r in inc if r["pose"] == "lower"),
        "c3b_pass": max(r["silhouette_px"] for r in inc if r["pose"] != "lower") <= 0.1,
        "c8_observe_ms_median": float(np.median(latencies) * 1e3),
        "c8_observe_ms_p95": float(np.percentile(latencies, 95) * 1e3),
    }
    run = create_run("a1_backprojection", {
        "script": "scripts/a1_backprojection.py", "seeds": seeds, "arm_poses": ARM_POSES,
        "min_object_pixels": MIN_PIXELS, "max_points_per_obs": args.max_points,
        "scene": dataclasses.asdict(cfg) | {"repo_root": "<repo>"}})
    write_metrics(run, metrics)
    write_rows(run, rows)
    print(run)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
