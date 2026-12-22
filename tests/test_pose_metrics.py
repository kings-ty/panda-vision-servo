"""Pose metrics against hand-computed cases."""
import numpy as np

from panda_core.eval.pose_metrics import RZ180, pose_errors

PTS = np.array([[0.1, 0, 0], [-0.1, 0, 0], [0, 0.02, 0], [0, -0.02, 0.15]])


def T(R=np.eye(3), t=(0, 0, 0)):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, t
    return out


def rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def rx(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def test_identity():
    e = pose_errors(T(), T(), PTS)
    assert e.trans_mm == 0 and e.rot_deg < 1e-6 and e.add_mm == 0 and e.grasp_ok


def test_translation():
    e = pose_errors(T(t=(0.003, 0.004, 0)), T(), PTS)
    assert np.isclose(e.trans_mm, 5) and np.isclose(e.xy_mm, 5) and np.isclose(e.add_mm, 5)


def test_symmetric_flip():
    e = pose_errors(T(RZ180), T(), PTS)
    assert np.isclose(e.rot_deg, 180) and e.rot_sym_deg < 1e-6 and e.yaw_err_mod180_deg < 1e-6


def test_yaw_mod_180():
    assert np.isclose(pose_errors(T(rz(175)), T(), PTS).yaw_err_mod180_deg, 5)


def test_grasp_rejects_tilt_and_height():
    """An upside-down estimate with the right x, y and yaw must fail the grasp criterion."""
    assert not pose_errors(T(rx(180), (0, 0, 0.15)), T(), PTS).grasp_ok
    assert not pose_errors(T(rx(12)), T(), PTS).grasp_ok
    assert not pose_errors(T(t=(0, 0, 0.011)), T(), PTS).grasp_ok
    assert pose_errors(T(rz(9), (0.007, 0, 0.009)), T(), PTS).grasp_ok


def test_adds_le_add():
    e = pose_errors(T(rz(30), (0.01, 0, 0)), T(), PTS)
    assert e.adds_mm <= e.add_mm + 1e-9
