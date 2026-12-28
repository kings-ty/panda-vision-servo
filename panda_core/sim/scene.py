"""The single-object Panda scene without ROS.

Loads the same XML as sim_node and patches the object mesh path the same way, so no model file
is edited. reset(seed) places the object, lets it settle, then puts the arm in a camera pose.
"""
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .. import REPO_ROOT
from ..types import Observation, PoseEstimate
from .camera import intrinsics_from_fovy, optical_extrinsics

SCENE_XML = "mujoco_menagerie/franka_emika_panda/mjx_single_cube.xml"
OBJECT_STL = "object_h150mm_rot_x.stl"

# Arm joint positions. "home" is the keyframe; PRE_GRASP and LOWER are servo_node's waypoints.
ARM_POSES = {
    "home": [0, 0.3, 0, -1.57079, 0, 2.0, -0.7853],
    "pre_grasp": [0, 0.529, 0, -1.57, 0, 2.28, 0.695],
    "lower": [0, 0.75, 0, -1.57, 0, 2.6, 0.695],
}
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
GRIPPER_OPEN = 0.04


@dataclass
class SceneConfig:
    width: int = 640
    height: int = 480
    fovy: float = 60.0                       # sim_node's default
    camera: str = "hand_cam"
    object_xy: tuple = (0.7, 0.0)            # keyframe "home" position
    object_xy_range: float = 0.03            # uniform +- m
    object_r_range: tuple | None = None      # (r0, r1) m: offset uniform over this ring instead
    object_yaw_range: tuple = (0.0, 180.0)   # uniform, deg
    object_drop_z: float = 0.03              # keyframe "home" height
    settle_s: float = 2.0
    arm_pose: str = "home"
    repo_root: str = field(default_factory=lambda: str(REPO_ROOT))

    def to_dict(self) -> dict:
        return asdict(self)


def load_model(repo_root: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(repo_root / SCENE_XML))
    for mesh in spec.meshes:
        if mesh.name == "aligned_object":
            mesh.file = str(repo_root / OBJECT_STL)
    return spec.compile()


class SimScene:
    OBJECT = "box"          # body and geom name of the object to grasp (SortScene changes it)

    def _build_model(self) -> mujoco.MjModel:
        return load_model(Path(self.cfg.repo_root))

    def __init__(self, cfg: SceneConfig | None = None):
        self.cfg = cfg or SceneConfig()
        self.model = self._build_model()
        self.data = mujoco.MjData(self.model)
        self.cam_id = self.model.camera(self.cfg.camera).id
        self.model.cam_fovy[self.cam_id] = self.cfg.fovy
        self.intrinsics = intrinsics_from_fovy(self.cfg.width, self.cfg.height, self.cfg.fovy)
        self.object_body = self.model.body(self.OBJECT).id
        self.object_geom = self.model.geom(self.OBJECT).id
        self.floor_geom = self.model.geom("floor").id
        self._obj_qadr = self.model.jnt_qposadr[self.model.body_jntadr[self.object_body]]
        self._arm_qadr = [self.model.jnt_qposadr[self.model.joint(j).id] for j in ARM_JOINTS]
        self._q_adr = self._arm_qadr + [self.model.jnt_qposadr[self.model.joint("finger_joint1").id]]
        self._renderer = mujoco.Renderer(self.model, self.cfg.height, self.cfg.width)
        # The first RGB render of a new Renderer differs from every later one (floor shading,
        # mostly the shadow pass; depth and segmentation are unaffected). Render once at the home
        # keyframe and discard it, so a seed's observation does not depend on render history.
        # Found in A3; docs/track-a/A1.md, "Post-hoc fix".
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)
        self._render()
        self.seed = None

    def reset(self, seed: int, arm_pose: str | None = None) -> None:
        """Place the object from the seed, let it settle with the arm at home, then move the arm."""
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        if cfg.object_r_range is None:
            off = rng.uniform(-cfg.object_xy_range, cfg.object_xy_range, 2)
        else:   # A3: uniform over the ring's area
            r0, r1 = cfg.object_r_range
            r = np.sqrt(rng.uniform(r0 ** 2, r1 ** 2))
            th = rng.uniform(0, 2 * np.pi)
            off = r * np.array([np.cos(th), np.sin(th)])
        xy = np.asarray(cfg.object_xy) + off
        yaw = np.deg2rad(rng.uniform(*cfg.object_yaw_range))
        a = self._obj_qadr
        d.qpos[a:a + 3] = [xy[0], xy[1], cfg.object_drop_z]
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, round(cfg.settle_s / m.opt.timestep))
        self.set_arm(arm_pose or cfg.arm_pose)
        self.seed = seed

    def set_arm(self, pose: str | np.ndarray) -> None:
        """Put the arm at a joint configuration kinematically (no stepping), for camera views."""
        q = np.asarray(ARM_POSES[pose] if isinstance(pose, str) else pose, float)
        self.data.qpos[self._arm_qadr] = q
        self.data.ctrl[:7] = q
        mujoco.mj_forward(self.model, self.data)

    def _render(self, depth: bool = False, segmentation: bool = False) -> np.ndarray:
        r = self._renderer
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        if depth:
            r.enable_depth_rendering()
        if segmentation:
            r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=self.cam_id)
        return r.render()

    def observe(self) -> Observation:
        rgb = self._render()
        depth = self._render(depth=True).astype(np.float32)
        return Observation(
            rgb=rgb,
            depth=depth,
            intrinsics=self.intrinsics,
            T_world_cam=optical_extrinsics(self.data, self.cam_id),
            q=self.data.qpos[self._q_adr].copy(),
            stamp=float(self.data.time),
        )

    # Evaluation and data generation only. Perception must not call these.
    def segmentation(self) -> np.ndarray:
        seg = self._render(segmentation=True)
        return (seg[..., 0] == self.object_geom) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))

    def gt_object_pose(self) -> PoseEstimate:
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[self.object_body].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.object_body]
        return PoseEstimate(T, 1.0, True, "gt", float(self.data.time))

    def close(self) -> None:
        self._renderer.close()
