"""The original HSV servo, unmodified, without ROS (A4 baseline).

servo_node.ServoNode and detection.detect_red are imported from src/panda_vision_servo as they
are; rclpy and the message types are replaced by stubs only while importing. The loop is
sim_node's: every 10 ms of sim time two mj_steps then joint_states -> on_joints -> ctrl (via
SimRobot, so gravity compensation and evaluation hooks are the same as for the pose grasp), and
the camera at 30 Hz of sim time -> detect_red -> on_error. Idealised: no message latency, and the
callbacks run in a fixed order. Not compared against a Docker ROS run (A4.md).
"""
import importlib
import importlib.util
import sys
import types

from .. import REPO_ROOT

SRC = REPO_ROOT / "src" / "panda_vision_servo"
CAMERA_HZ = 30.0       # params.yaml sim_node.camera_hz
MIN_AREA = 30.0        # params.yaml vision_node.min_area


class _Stamp:
    def __init__(self, t=0.0):
        self.t = t


class _Header:
    def __init__(self, t=0.0):
        self.stamp = _Stamp(t)


class _Point:
    def __init__(self):
        self.x = self.y = self.z = 0.0


class _PointStamped:
    def __init__(self, header=None):
        self.header = header or _Header()
        self.point = _Point()


def _stub_modules():
    class Param:
        def __init__(self, v):
            self.value = v

    class Log:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def error(self, *a, **k): pass

    class Node:
        def __init__(self, name): pass
        def declare_parameter(self, n, v): return Param(v)
        def create_publisher(self, *a, **k): return types.SimpleNamespace(publish=lambda m: None)
        def create_subscription(self, *a, **k): return None
        def get_logger(self): return Log()
        def destroy_node(self): pass

    class Time:
        def __init__(self, nanoseconds=0):
            self.nanoseconds = nanoseconds

        @staticmethod
        def from_msg(s):
            return Time(int(round(s.t * 1e9)))

    class Msg:
        def __init__(self, **k):
            self.__dict__.update(k)

    mods = {
        "rclpy": types.SimpleNamespace(init=lambda: None, spin=None, try_shutdown=lambda: None),
        "rclpy.node": types.SimpleNamespace(Node=Node),
        "rclpy.time": types.SimpleNamespace(Time=Time),
        "rclpy.executors": types.SimpleNamespace(ExternalShutdownException=Exception),
        "geometry_msgs": types.ModuleType("geometry_msgs"),
        "geometry_msgs.msg": types.SimpleNamespace(PointStamped=_PointStamped),
        "sensor_msgs": types.ModuleType("sensor_msgs"),
        "sensor_msgs.msg": types.SimpleNamespace(JointState=Msg),
        "std_msgs": types.ModuleType("std_msgs"),
        "std_msgs.msg": types.SimpleNamespace(Float64MultiArray=Msg, String=Msg),
    }
    return mods


def _load_file(name: str, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_servo():
    """(ServoNode, detect_red, servo module) from this checkout's original files, loaded by path
    under private names. By path, because an installed or earlier-imported `panda_vision_servo`
    may come from another checkout (found in A4: the venv's editable install points at another
    worktree). Neither file imports the other. The ROS stubs are removed again afterwards."""
    stubs = _stub_modules()
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    pkg = SRC / "panda_vision_servo"
    try:
        servo = _load_file("_a4_original_servo_node", pkg / "servo_node.py")
        det = _load_file("_a4_original_detection", pkg / "detection.py")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return servo.ServoNode, det.detect_red, servo


class HsvServo:
    """Drives the unmodified ServoNode on a SimRobot. `state` mirrors the node's state."""

    def __init__(self, scene, robot):
        ServoNode, self.detect_red, self.module = load_servo()
        self.scene, self.robot = scene, robot
        self.node = ServoNode()
        m = scene.model
        self._joints = [m.jnt_qposadr[m.joint(j).id] for j in
                        [f"joint{i}" for i in range(1, 8)] + ["finger_joint1"]]
        self.state = "START"
        self.frame_filter = None      # evaluation conditions: f(rgb) -> rgb, on every camera frame

    def _joint_state(self):
        d = self.scene.data
        return types.SimpleNamespace(header=_Header(float(d.time)),
                                     position=[float(d.qpos[a]) for a in self._joints])

    def run(self, max_t: float = 60.0):
        d = self.scene.data
        t_end = float(d.time) + max_t
        next_cam = float(d.time)
        while float(d.time) < t_end:
            self.robot.tick()                       # sim_node.step: 2 mj_steps
            if float(d.time) + 1e-9 >= next_cam:    # sim_node.publish_image -> vision_node
                rgb = self.scene._render()
                if self.frame_filter is not None:
                    rgb = self.frame_filter(rgb)
                det = self.detect_red(rgb, MIN_AREA)
                msg = _PointStamped(_Header(float(d.time)))
                if det:
                    msg.point.x, msg.point.y, msg.point.z = det.err_x, det.err_y, det.width
                self.node.on_error(msg)
                next_cam += 1.0 / CAMERA_HZ
            self.node.on_joints(self._joint_state())  # -> servo_node.update, publishes ctrl
            self.robot.command(self.node.ctrl[:7], self.node.ctrl[7])   # sim_node.on_command
            self.state = self.node.state
            if self.state in ("DONE", "FAILED"):
                break
        if self.state not in ("DONE", "FAILED"):
            self.state = "FAILED"
        return self.state
