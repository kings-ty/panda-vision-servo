"""Run pose estimators over seeded scenes and summarise against ground truth (A2)."""
import dataclasses

import numpy as np

from ..perception.model import load_reference
from ..perception.pose import PoseConfig, PoseEstimator
from ..sim import SimScene
from .pose_metrics import pose_errors

GATE_POSES = ("home", "pre_grasp")


def run_trials(variants: dict[str, PoseConfig], seeds, poses, error_points: int = 2000,
               log=print) -> list[dict]:
    """One row per (seed, arm pose, variant). Each scene is rendered once for all variants."""
    scene = SimScene()
    err_pts = load_reference("full", error_points).points
    est = {k: PoseEstimator(c, load_reference(c.reference, rest=c.rest))
           for k, c in variants.items()}
    rows = []
    for seed in seeds:
        for pose in poses:
            scene.reset(seed, pose)
            obs = scene.observe()
            T_gt = scene.gt_object_pose().T_world_obj
            for name, e in est.items():
                r = e.estimate(obs)
                d = e.last_debug
                row = dict(seed=seed, pose=pose, variant=name, init=e.cfg.init,
                           reference=e.cfg.reference, valid=r.valid, confidence=r.confidence,
                           has_estimate=bool("fitness" in d))
                er = pose_errors(r.T_world_obj, T_gt, err_pts)
                row.update(dataclasses.asdict(er))
                row.update({k: d.get(k, np.nan) for k in (
                    "object_pixels", "dropped_near_table", "scene_points", "fitness", "rmse",
                    "iou", "below_table", "free_space_miss", "mask_on_border", "candidates",
                    "ms_mask", "ms_cloud", "ms_init", "ms_icp", "ms_total")})
                row.update(gt_x=T_gt[0, 3], gt_y=T_gt[1, 3], gt_z=T_gt[2, 3],
                           est_x=r.T_world_obj[0, 3], est_y=r.T_world_obj[1, 3],
                           est_z=r.T_world_obj[2, 3])
                rows.append(row)
        log(f"seed {seed} done")
    scene.close()
    return rows


def summarise(rows: list[dict], min_confidence: float | None = None) -> dict:
    """Metrics per variant and arm pose, plus the gate (home + pre_grasp pooled)."""
    out = {}
    for name in dict.fromkeys(r["variant"] for r in rows):
        out[name] = {}
        groups = {p: [r for r in rows if r["variant"] == name and r["pose"] == p]
                  for p in dict.fromkeys(r["pose"] for r in rows)}
        groups["gate"] = [r for r in rows if r["variant"] == name and r["pose"] in GATE_POSES]
        for g, rs in groups.items():
            if not rs:
                continue
            valid = [r for r in rs if (r["confidence"] >= min_confidence if min_confidence
                                       is not None else r["valid"])]
            m = {
                "n": len(rs),
                "valid_rate": len(valid) / len(rs),
                "trans_mm_median_valid": float(np.median([r["trans_mm"] for r in valid]))
                if valid else None,
                "rot_sym_deg_median_valid": float(np.median([r["rot_sym_deg"] for r in valid]))
                if valid else None,
                "trans_mm_median_all": float(np.median([r["trans_mm"] for r in rs])),
                "rot_sym_deg_median_all": float(np.median([r["rot_sym_deg"] for r in rs])),
                # valid=False counts as a failure
                "adds_success_rate": sum(r["adds_success"] for r in valid) / len(rs),
                "grasp_success_rate": sum(r["grasp_ok"] for r in valid) / len(rs),
                "false_valid_rate": sum(not r["grasp_ok"] for r in valid) / len(rs),
                "grasp_ok_ignoring_valid": sum(r["grasp_ok"] for r in rs) / len(rs),
                "adds_ok_ignoring_valid": sum(r["adds_success"] for r in rs) / len(rs),
                "ms_median": float(np.nanmedian([r["ms_total"] for r in rs])),
                "ms_p95": float(np.nanpercentile([r["ms_total"] for r in rs], 95)),
            }
            out[name][g] = m
    return out


def gate(m: dict) -> dict:
    """A2 criteria 1-3 and 8 on a pooled gate summary."""
    checks = {
        "c1_trans_median_le_5mm": m["trans_mm_median_valid"] is not None
        and m["trans_mm_median_valid"] <= 5.0,
        "c1_rot_median_le_3deg": m["rot_sym_deg_median_valid"] is not None
        and m["rot_sym_deg_median_valid"] <= 3.0,
        "c2_adds_ge_95pct": m["adds_success_rate"] >= 0.95,
        "c2_grasp_ge_90pct": m["grasp_success_rate"] >= 0.90,
        "c3_false_valid_le_2pct": m["false_valid_rate"] <= 0.02,
        "c8_latency_median_le_300ms": m["ms_median"] <= 300,
    }
    checks["all"] = all(checks.values())
    return checks
