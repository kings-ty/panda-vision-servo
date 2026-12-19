"""A2 estimator on tuning-seed scenes (evaluation seeds 0-99 stay untouched)."""
import dataclasses

import numpy as np
import pytest

from panda_core.eval.pose_metrics import pose_errors
from panda_core.perception.model import load_reference
from panda_core.perception.pose import PoseConfig, PoseEstimator


@pytest.fixture(scope="module")
def estimator():
    return PoseEstimator(PoseConfig(), load_reference("decimated"))


@pytest.fixture(scope="module")
def err_pts():
    return load_reference("full", 2000).points


@pytest.mark.parametrize("seed,pose", [(1000, "home"), (1000, "pre_grasp"), (1002, "home"),
                                       (1005, "pre_grasp")])
def test_grasp_criterion(scene, estimator, err_pts, seed, pose):
    scene.reset(seed, pose)
    est = estimator.estimate(scene.observe())
    e = pose_errors(est.T_world_obj, scene.gt_object_pose().T_world_obj, err_pts)
    assert est.source == "perception"
    assert e.grasp_ok and e.adds_success, e
    # valid is not asserted per scene: min_confidence keeps 95% of correct tuning estimates valid


def test_valid_on_clear_view(scene, estimator):
    scene.reset(1000, "home")
    assert estimator.estimate(scene.observe()).valid


def test_no_red_is_invalid(scene, estimator):
    scene.reset(1000, "home")
    obs = scene.observe()
    grey = dataclasses.replace(obs, rgb=np.full_like(obs.rgb, 90))
    est = estimator.estimate(grey)
    assert not est.valid and est.confidence == 0.0


def test_resting_tilt_from_model():
    """The base facet of the reference model, not ground truth, sets the tilt (a few degrees)."""
    for rest in ("stable", "largest"):
        up = load_reference("decimated", rest=rest).rest_up
        assert 1.0 < np.degrees(np.arccos(up[2])) < 8.0


def test_stable_facet_holds_the_centre_of_mass():
    """The stable rule (centre of mass inside the facet) differs from the
    largest-facet rule on this scan (A2 retry 1)."""
    ref = load_reference("decimated")
    a, b = ref.rest_up, load_reference("decimated", rest="largest").rest_up
    assert np.degrees(np.arccos(np.clip(a @ b, -1, 1))) > 1.0


def test_inside_convex():
    from panda_core.perception.model import _inside_convex
    sq = np.array([[0, 0], [0.01, 0], [0.01, 0.01], [0, 0.01]])
    assert _inside_convex(sq, np.array([0.005, 0.005]))
    assert not _inside_convex(sq, np.array([0.02, 0.005]))
