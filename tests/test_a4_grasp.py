"""A4 completion criteria 2-9 (docs/track-a/A4.md)."""
import ast
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import pytest

import panda_core
from panda_core import REPO_ROOT
from panda_core.control import ArmIK, plan_segment
from panda_core.control.trajectory import SPEED_MARGIN, peak_tcp_speed
from panda_core.eval import a4
from panda_core.eval.hsv_replay import HsvServo, load_servo
from panda_core.grasp import GraspConfig, grasp_frame
from panda_core.grasp.machine import SERVO_PLACE
from panda_core.sim import ARM_POSES
from panda_core.sim.robot import SimRobot


@pytest.fixture(scope="module")
def ik(scene):
    return ArmIK(scene.model)


def _yaw(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [0.7, 0.0, 0.0]
    return T


# --- criterion 2: IK -------------------------------------------------------------------------
def test_ik_reaches_random_targets(ik):
    rng = np.random.default_rng(0)
    q_home = np.array(ARM_POSES["pre_grasp"])
    for _ in range(50):
        q_t = np.clip(q_home + rng.uniform(-0.4, 0.4, 7), ik.lo, ik.hi)
        p, R = ik.fk(q_t)
        r = ik.solve(p, R, q_home)
        assert r.pos_err < 1e-3 and r.rot_err_deg < 0.5, (r.pos_err, r.rot_err_deg)
        assert np.all(r.q >= ik.lo) and np.all(r.q <= ik.hi)


# --- criterion 3: gravity compensation -----------------------------------------------------------
@pytest.mark.parametrize("pose", ["home", "pre_grasp", "lower"])
def test_gravity_compensation_holds_pose(scene, ik, pose):
    drift = {}
    for comp in (True, False):
        scene.reset(0, pose)
        robot = SimRobot(scene, gravcomp=comp)
        robot.open_fingers_now()
        robot.hold_current(0.04)
        p0, _ = ik.fk(robot.q())
        for _ in range(200):           # 2 s
            robot.tick()
        drift[comp] = np.linalg.norm(ik.fk(robot.q())[0] - p0)
    assert drift[True] < 1e-3, drift
    assert drift[False] > 1e-2, drift  # the test can see the sag it is meant to remove


# --- criterion 4: speed limits -------------------------------------------------------------------
def test_planned_speed_is_under_the_limit(ik):
    q0 = np.array(ARM_POSES["home"])
    q1 = np.array(ARM_POSES["pre_grasp"])
    for v in (0.1, 0.5):
        seg = plan_segment(ik, q0, q1, v, 0.04, 0.04)
        assert peak_tcp_speed(ik, q0, q1, seg.duration) <= SPEED_MARGIN * v * 1.01


# --- criterion 5: grasp frame --------------------------------------------------------------------
@pytest.mark.parametrize("yaw", range(0, 180, 15))
def test_grasp_frame_closes_across_the_width_and_is_reachable(ik, yaw):
    T = _yaw(yaw)
    _, R_ref = ik.fk(ARM_POSES["pre_grasp"])
    p, R = grasp_frame(T, GraspConfig().grasp_height, R_ref)
    ang = np.degrees(np.arccos(min(1.0, abs(R[:, 1] @ T[:3, 1]))))
    assert ang < 1.0
    p2, R2 = grasp_frame(T, GraspConfig().grasp_height, R @ np.diag([-1, -1, 1]))
    assert np.trace(R_ref.T @ R) >= np.trace(R_ref.T @ (R @ np.diag([-1, -1, 1]))) - 1e-9
    q = np.array(ARM_POSES["pre_grasp"])
    for dz in (0.10, 0.0, 0.15):
        r = ik.solve(p + [0, 0, dz], R, q)
        assert r.converged, (yaw, dz, r.pos_err, r.rot_err_deg)
        q = r.q


# --- criterion 6: failure detection and one retry -------------------------------------------------
def test_empty_hand_is_detected_and_retried_once(scene):
    row = a4.run_one(scene, 1000, "pose_perception_recovery", _estimator())
    assert row["detected_empty_first"] and row["attempts"] == 2
    assert row["failures"] == "empty_after_close"


def test_a_held_object_is_not_called_empty(scene):
    row = a4.run_one(scene, 1000, "pose_gt")
    assert not row["detected_empty_first"] and row["attempts"] == 1 and row["grasp_success"]


_EST = None


def _estimator():
    global _EST
    if _EST is None:
        from panda_core.perception.model import load_reference
        from panda_core.perception.pose import PoseConfig, PoseEstimator
        c = PoseConfig()
        _EST = PoseEstimator(c, load_reference(c.reference, rest=c.rest))
    return _EST


# --- criterion 7: no ground truth in the control path -----------------------------------------
BANNED_ATTRS = {"gt_object_pose", "segmentation", "data", "object_body", "object_geom", "_s",
                "xpos", "xmat"}
BANNED_MODULES = ("panda_core.eval", "panda_core.checks")


def _check_module(py: Path, allowed_attrs=frozenset()):
    tree = ast.parse(py.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                mod = "panda_core." + mod
            assert not mod.startswith(BANNED_MODULES), f"{py.name} imports {mod}"
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not a.name.startswith(BANNED_MODULES), f"{py.name} imports {a.name}"
        if isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS - allowed_attrs:
            raise AssertionError(f"{py.name} uses .{node.attr}")


def test_grasp_uses_no_ground_truth():
    for py in (Path(panda_core.__file__).parent / "grasp").rglob("*.py"):
        _check_module(py)


def test_control_uses_no_object_state():
    # IK reads hand poses from its own MjData (xpos/xmat/data), never the scene's
    for py in (Path(panda_core.__file__).parent / "control").rglob("*.py"):
        _check_module(py, allowed_attrs={"data", "xpos", "xmat"} if py.name == "ik.py" else frozenset())
    src = (Path(panda_core.__file__).parent / "control" / "ik.py").read_text()
    assert '"box"' not in src and "gt_object_pose" not in src


def test_sim_robot_exposes_no_state_access():
    public = {n for n in dir(SimRobot) if not n.startswith("_")}
    assert public == {"command", "finger", "hold_current", "observe", "open_fingers_now", "q",
                      "tick", "time"}


# --- criterion 8: the HSV baseline is the original code -------------------------------------
def test_hsv_replay_imports_the_original_files():
    ServoNode, detect_red, module = load_servo()
    src = REPO_ROOT / "src" / "panda_vision_servo" / "panda_vision_servo"
    assert Path(module.__file__).resolve() == (src / "servo_node.py").resolve()
    assert Path(detect_red.__code__.co_filename).resolve() == (src / "detection.py").resolve()
    assert list(module.PLACE) == SERVO_PLACE
    import sys
    import types
    for k in ("rclpy", "rclpy.node", "std_msgs.msg"):     # the stubs were removed again
        assert not isinstance(sys.modules.get(k), types.SimpleNamespace), k


def test_original_files_unchanged():
    base = subprocess.run(["git", "merge-base", "HEAD", "origin/main"], cwd=REPO_ROOT,
                          capture_output=True, text=True).stdout.strip()
    if not base:
        pytest.skip("origin/main not available")
    r = subprocess.run(["git", "diff", "--quiet", base, "--", "src/panda_vision_servo",
                        "mujoco_menagerie"], cwd=REPO_ROOT)
    assert r.returncode == 0


def test_hsv_servo_on_the_original_demo_scene(scene):
    m, d = scene.model, scene.data
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    robot = SimRobot(scene, gravcomp=False)
    z0 = float(d.xpos[scene.object_body][2])
    zmax = [z0]
    robot.hooks.append(lambda m_, d_: zmax.__setitem__(0, max(zmax[0], float(d_.xpos[scene.object_body][2]))))
    hsv = HsvServo(scene, robot)
    assert hsv.run(40.0) == "DONE"
    assert zmax[0] - z0 > 0.10


# --- criterion 9: determinism and history independence -----------------------------------------
def _strip(r):
    return {k: v for k, v in r.items() if k != "wall_s"}


def test_same_seed_same_row_in_any_order():
    from panda_core.sim import SimScene
    est = _estimator()
    s1, s2 = SimScene(), SimScene()
    try:
        fwd = [a4.run_one(s1, sd, "pose_perception", est) for sd in (1000, 1001)]
        rev = [a4.run_one(s2, sd, "pose_perception", est) for sd in (1001, 1000)][::-1]
        assert [_strip(r) for r in fwd] == [_strip(r) for r in rev]
        h1 = a4.run_one(s1, 1002, "hsv_servo")
        h2 = a4.run_one(SimScene(), 1002, "hsv_servo")
        assert _strip(h1) == _strip(h2)
    finally:
        s1.close()
        s2.close()


def test_monitor_flags_a_simulator_reset(scene):
    """MuJoCo's automatic reset on bad accelerations must not count as an ordinary trial."""
    scene.reset(1000, "home")
    from panda_core.control import ArmIK
    mon = a4.Monitor(scene, ArmIK(scene.model).tcp_in_hand, lambda: "approach")
    m, d = scene.model, scene.data
    mon(m, d)
    assert not mon.r["sim_unstable"]
    mujoco.mj_resetData(m, d)          # what MuJoCo does after mjWARN_BADQACC: time jumps back
    mujoco.mj_forward(m, d)
    mon(m, d)
    assert mon.r["sim_unstable"]
