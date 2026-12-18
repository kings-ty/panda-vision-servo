"""A3 evaluation harness: condition axes x seeds x pose sources (docs/track-a/A3.md).

Axes are varied one at a time around the baseline (pre_grasp view, tuning object distribution,
no noise, no occlusion). Every source produces a PoseEstimate through the same path:
``perception`` is the A2 estimator, ``gt`` the simulator's pose and ``gt_noise`` that pose with
horizontal and yaw noise, as a check of the metrics.
"""
import dataclasses
import math

import numpy as np

from ..perception.model import load_reference
from ..perception.pose import PoseConfig, PoseEstimator
from ..sim import SimScene
from ..sim.scene import ARM_POSES
from ..types import PoseEstimate
from . import conditions
from .pose_metrics import pose_errors


def lerp_pose(a: str, b: str, t: float) -> np.ndarray:
    q = (1 - t) * np.asarray(ARM_POSES[a], float) + t * np.asarray(ARM_POSES[b], float)
    return tuple(float(x) for x in q)


@dataclasses.dataclass(frozen=True)
class Level:
    label: str
    arm: object = "pre_grasp"        # ARM_POSES name or 7 joint values
    r_range: tuple | None = None     # object offset ring; None = the tuning box (+-3 cm)
    sigma: float = 0.0               # m, depth noise
    dropout: float = 0.0             # share of valid depth pixels set to 0
    occlusion: float = 0.0           # share of the object mask covered


AXES = {
    "position": [Level("tuning box +-3cm"), Level("ring 3-6cm", r_range=(0.03, 0.06)),
                 Level("ring 6-9cm", r_range=(0.06, 0.09))],
    "depth_noise": [Level("0"), Level("1mm", sigma=0.001), Level("2mm", sigma=0.002),
                    Level("4mm", sigma=0.004), Level("1mm+5%drop", sigma=0.001, dropout=0.05),
                    Level("2mm+5%drop", sigma=0.002, dropout=0.05),
                    Level("4mm+5%drop", sigma=0.004, dropout=0.05)],
    "occlusion": [Level("0"), Level("10%", occlusion=0.10), Level("25%", occlusion=0.25),
                  Level("40%", occlusion=0.40)],
    "distance": [Level("home", arm="home"),
                 Level("home-pre_grasp", arm=lerp_pose("home", "pre_grasp", 0.5)),
                 Level("pre_grasp", arm="pre_grasp"),
                 Level("pre_grasp-lower", arm=lerp_pose("pre_grasp", "lower", 0.5)),
                 Level("lower", arm="lower")],
}

GT_NOISE_XY = 0.005                      # m per axis
GT_NOISE_YAW = 2.0                       # deg


def gt_noise(T: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, 7])
    dx, dy = rng.normal(0, GT_NOISE_XY, 2)
    a = np.radians(rng.normal(0, GT_NOISE_YAW))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    out = T.copy()
    out[:3, :3] = Rz @ T[:3, :3]
    out[:2, 3] += (dx, dy)
    return out


def gt_noise_expected_grasp() -> float:
    """P(xy error <= 10 mm) x P(|yaw error| <= 10 deg) for the gt_noise source (z, tilt exact)."""
    from .pose_metrics import GRASP_XY, GRASP_YAW
    p_xy = 1 - math.exp(-GRASP_XY ** 2 / (2 * GT_NOISE_XY ** 2))      # Rayleigh
    p_yaw = math.erf(GRASP_YAW / (GT_NOISE_YAW * math.sqrt(2)))
    return p_xy * p_yaw


def _observe(scene: SimScene, seed: int, level: Level, cache: dict):
    """Observation and condition bookkeeping for one (seed, level); renders are shared."""
    key = (level.r_range, level.arm if isinstance(level.arm, str) else tuple(level.arm))
    if key not in cache:
        scene.cfg.object_r_range = level.r_range
        scene.reset(seed, "home")
        scene.set_arm(level.arm if isinstance(level.arm, str) else np.asarray(level.arm))
        obs = scene.observe()
        T_gt = scene.gt_object_pose().T_world_obj
        cache[key] = (obs, T_gt, scene.segmentation())
    obs, T_gt, seg = cache[key]
    info = {"cam_obj_dist_m": float(np.linalg.norm(obs.T_world_cam[:3, 3] - T_gt[:3, 3])),
            "cam_height_m": float(obs.T_world_cam[2, 3]),
            "obj_offset_m": float(np.linalg.norm(T_gt[:2, 3] - np.asarray(scene.cfg.object_xy)))}
    out = obs
    if level.sigma or level.dropout:
        out = conditions.depth_noise(out, level.sigma, level.dropout, seed)
        ok = np.isfinite(obs.depth) & (obs.depth > 0)
        kept = ok & (out.depth > 0)
        info["noise_std_m"] = float(np.std((out.depth - obs.depth)[kept]))
        info["dropout_measured"] = float(1 - kept.sum() / ok.sum())
    if level.occlusion:
        out, info["occlusion_achieved"] = conditions.occlude(out, level.occlusion, seed, seg)
    return out, T_gt, info


def run(seeds, axes: dict | None = None, sources=("perception", "gt", "gt_noise"),
        pose_cfg: PoseConfig | None = None, error_points: int = 2000, log=print) -> list[dict]:
    axes = axes or AXES
    cfg = pose_cfg or PoseConfig()
    est = PoseEstimator(cfg, load_reference(cfg.reference, rest=cfg.rest))
    err_pts = load_reference("full", error_points).points
    scene = SimScene()
    rows = []
    try:
        for seed in seeds:
            cache: dict = {}
            for axis, levels in axes.items():
                for li, level in enumerate(levels):
                    obs, T_gt, info = _observe(scene, seed, level, cache)
                    for src in sources:
                        dbg = {}
                        if src == "perception":
                            r = est.estimate(obs)
                            dbg = est.last_debug
                        elif src == "gt":
                            r = PoseEstimate(T_gt, 1.0, True, "gt", obs.stamp)
                        elif src == "gt_noise":
                            r = PoseEstimate(gt_noise(T_gt, seed), 1.0, True, "gt_noise", obs.stamp)
                        else:
                            raise ValueError(src)
                        row = dict(seed=seed, axis=axis, level=level.label, level_idx=li,
                                   source=src, valid=bool(r.valid), confidence=r.confidence)
                        row.update(dataclasses.asdict(pose_errors(r.T_world_obj, T_gt, err_pts)))
                        row.update(info)
                        row.update({k: dbg.get(k, np.nan) for k in (
                            "object_pixels", "fitness", "iou", "free_space_miss", "ms_total")})
                        rows.append(row)
            scene.cfg.object_r_range = None
            log(f"seed {seed} done")
    finally:
        scene.cfg.object_r_range = None
        scene.close()
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _med(xs):
    xs = [x for x in xs if x == x]
    return float(np.median(xs)) if xs else None


def group_metrics(rs: list[dict]) -> dict:
    n = len(rs)
    valid = [r for r in rs if r["valid"]]
    k_grasp = sum(r["grasp_ok"] for r in valid)
    k_adds = sum(r["adds_success"] for r in valid)
    k_fv = sum(not r["grasp_ok"] for r in valid)
    m = {"n": n, "valid_rate": len(valid) / n,
         "grasp_success_rate": k_grasp / n, "grasp_ci95": wilson(k_grasp, n),
         "adds_success_rate": k_adds / n, "adds_ci95": wilson(k_adds, n),
         "false_valid_rate": k_fv / n, "false_valid_ci95": wilson(k_fv, n),
         "grasp_ok_ignoring_valid": sum(r["grasp_ok"] for r in rs) / n,
         "trans_mm_median_valid": _med([r["trans_mm"] for r in valid]),
         "rot_sym_deg_median_valid": _med([r["rot_sym_deg"] for r in valid]),
         "add_mm_median_valid": _med([r["add_mm"] for r in valid]),
         "adds_mm_median_valid": _med([r["adds_mm"] for r in valid]),
         "ms_median": _med([r["ms_total"] for r in rs]),
         "ms_p95": float(np.nanpercentile([r["ms_total"] for r in rs], 95))
         if any(r["ms_total"] == r["ms_total"] for r in rs) else None}
    for k in ("cam_obj_dist_m", "occlusion_achieved", "noise_std_m", "dropout_measured",
              "obj_offset_m"):
        vals = [r[k] for r in rs if k in r and r[k] == r[k]]
        if vals:
            m[k + "_median"] = float(np.median(vals))
    return m


def summarise(rows: list[dict], axes: dict | None = None) -> dict:
    axes = axes or AXES
    out = {}
    for src in dict.fromkeys(r["source"] for r in rows):
        out[src] = {}
        for axis, levels in axes.items():
            out[src][axis] = {}
            for lv in levels:
                rs = [r for r in rows if r["source"] == src and r["axis"] == axis
                      and r["level"] == lv.label]
                if rs:
                    out[src][axis][lv.label] = group_metrics(rs)
    return out


def breakdown(summary: dict, axes: dict | None = None, grasp_min: float = 0.90,
              false_valid_max: float = 0.02) -> dict:
    """Per source and axis: the first level (in axis order) where grasp success drops below
    grasp_min, and the first where false-valid exceeds false_valid_max (None: never)."""
    axes = axes or AXES
    out = {}
    for src, per_axis in summary.items():
        out[src] = {}
        for axis, levels in axes.items():
            ms = [(lv.label, per_axis[axis].get(lv.label)) for lv in levels]
            out[src][axis] = {
                "grasp_below": next((l for l, m in ms if m and m["grasp_success_rate"] < grasp_min),
                                    None),
                "false_valid_above": next((l for l, m in ms
                                           if m and m["false_valid_rate"] > false_valid_max), None)}
    return out
