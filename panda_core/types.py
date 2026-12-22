"""Data passed between simulation, perception and control.

Observation is the only input perception may use. It deliberately holds no MjData, MjModel,
segmentation or ground-truth pose, so ground truth cannot leak into perception.
"""
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float  # px, pinhole, no distortion
    fy: float
    cx: float
    cy: float

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray            # (H, W, 3) uint8
    depth: np.ndarray          # (H, W) float32, m, optical z (planar depth)
    intrinsics: CameraIntrinsics
    T_world_cam: np.ndarray    # 4x4, ROS optical convention (+z forward, +y down)
    q: np.ndarray              # joint positions: 7 arm + finger_joint1
    stamp: float               # sim time, s


PoseSource = Literal["gt", "gt_noise", "perception"]


@dataclass(frozen=True)
class PoseEstimate:
    T_world_obj: np.ndarray    # 4x4
    confidence: float          # 0..1
    valid: bool
    source: PoseSource
    stamp: float
