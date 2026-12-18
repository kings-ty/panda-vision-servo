"""A3 criteria 2-6: conditions apply as set, the baseline matches A2, GT stays out, determinism,
metric sanity. Tuning seeds only (1000+); evaluation seeds 4000-4099 stay unseen."""
import ast
import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest

import panda_core
from panda_core.eval import conditions
from panda_core.eval.harness import (AXES, Level, _observe, gt_noise, gt_noise_expected_grasp,
                                     run, wilson)
from panda_core.eval.pose_eval import run_trials
from panda_core.eval.pose_metrics import pose_errors
from panda_core.perception.pose import PoseConfig


@pytest.fixture(scope="module")
def base(scene):
    scene.reset(1000, "pre_grasp")
    return scene.observe(), scene.segmentation()


# --- criterion 2: conditions apply as set -------------------------------------------------------
@pytest.mark.parametrize("sigma,dropout", [(0.001, 0.0), (0.004, 0.0), (0.002, 0.05)])
def test_depth_noise_level(base, sigma, dropout):
    obs, _ = base
    out = conditions.depth_noise(obs, sigma, dropout, seed=3)
    ok = np.isfinite(obs.depth) & (obs.depth > 0)
    kept = ok & (out.depth > 0)
    assert abs(np.std((out.depth - obs.depth)[kept]) / sigma - 1) < 0.05
    assert abs((1 - kept.sum() / ok.sum()) - dropout) < 0.01


@pytest.mark.parametrize("fraction", [0.10, 0.25, 0.40])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_occlusion_fraction(base, fraction, seed):
    obs, seg = base
    out, achieved = conditions.occlude(obs, fraction, seed, seg)
    hidden = (out.rgb != obs.rgb).any(-1) & seg
    assert abs(achieved - fraction) <= 0.03
    assert abs(hidden.sum() / seg.sum() - achieved) < 0.01
    # the occluder is in front of what it covers
    changed = out.depth != obs.depth
    assert (out.depth[changed] < obs.depth[changed]).all()


def test_object_ring(scene):
    try:
        for r0, r1 in ((0.03, 0.06), (0.06, 0.09)):
            scene.cfg.object_r_range = (r0, r1)
            for seed in (1000, 1001, 1002, 1003):
                scene.reset(seed, "home")
                off = np.linalg.norm(scene.gt_object_pose().T_world_obj[:2, 3]
                                     - np.asarray(scene.cfg.object_xy))
                assert r0 - 0.01 < off < r1 + 0.01, off    # settling moves it a little
    finally:
        scene.cfg.object_r_range = None


def test_camera_distance_monotonic(scene):
    d = [_observe(scene, 1000, lv, {})[2]["cam_obj_dist_m"] for lv in AXES["distance"]]
    assert all(a > b for a, b in zip(d, d[1:])), d


# --- criterion 3: the baseline is the A2 evaluation path ----------------------------------------
def test_baseline_matches_a2():
    seeds = [1000, 1001]
    axes = {"baseline": [Level("0")]}
    h = run(seeds, axes, sources=("perception",), log=lambda *a: None)
    a2 = run_trials({"plane_prior": PoseConfig()}, seeds, ("pre_grasp",), log=lambda *a: None)
    keys = ("valid", "confidence", "trans_mm", "rot_sym_deg", "adds_mm", "grasp_ok")
    for x, y in zip(h, a2):
        assert {k: x[k] for k in keys} == {k: y[k] for k in keys}


# --- criterion 4: GT isolation ------------------------------------------------------------------
def test_condition_signatures():
    assert list(inspect.signature(conditions.depth_noise).parameters) == [
        "obs", "sigma", "dropout", "seed"]
    assert list(inspect.signature(conditions.occlude).parameters) == [
        "obs", "fraction", "seed", "object_mask"]


def test_conditions_import_no_simulator():
    src = Path(panda_core.__file__).parent / "eval" / "conditions.py"
    for node in ast.walk(ast.parse(src.read_text())):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ""
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [mod]
            for n in names:
                assert "sim" not in n.split(".") and not n.startswith("mujoco"), n


# --- criterion 5: determinism -------------------------------------------------------------------
def test_conditions_deterministic_and_pure(base):
    obs, seg = base
    before = obs.depth.copy(), obs.rgb.copy()
    a = conditions.depth_noise(obs, 0.002, 0.05, 9)
    b = conditions.depth_noise(obs, 0.002, 0.05, 9)
    assert np.array_equal(a.depth, b.depth)
    c, _ = conditions.occlude(obs, 0.25, 9, seg)
    d, _ = conditions.occlude(obs, 0.25, 9, seg)
    assert np.array_equal(c.rgb, d.rgb) and np.array_equal(c.depth, d.depth)
    assert np.array_equal(obs.depth, before[0]) and np.array_equal(obs.rgb, before[1])


# --- criterion 6: metric sanity -----------------------------------------------------------------
def test_gt_noise_matches_expectation():
    pts = np.random.default_rng(0).normal(0, 0.05, (300, 3))
    T = np.eye(4)
    ok = [pose_errors(gt_noise(T, s), T, pts).grasp_ok for s in range(2000)]
    assert abs(np.mean(ok) - gt_noise_expected_grasp()) < 0.02


def test_wilson():
    lo, hi = wilson(95, 100)
    assert 0.88 < lo < 0.90 and 0.97 < hi < 0.99
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0


def test_write_rows_with_differing_keys(tmp_path):
    from panda_core.runs import write_rows
    write_rows(tmp_path, [{"a": 1}, {"a": 2, "b": 3}])
    assert (tmp_path / "raw.csv").read_text().splitlines() == ["a,b", "1,", "2,3"]
