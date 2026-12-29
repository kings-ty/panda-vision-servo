"""The arm as the controller sees it: joint state, the gripper opening and the hand camera.

Control code gets a SimRobot, never MjData: it can read proprioception and observe(), command
joint targets, and advance time. Evaluation registers step hooks, which do see MjData (and so
the object); control code must not.

The arm keeps the model's own joint position actuators. Gravity and Coriolis forces are
compensated by applying qfrc_bias on the arm dofs before every step (A4.md, Pre-checks: the model
has no gravcomp, and editing body_gravcomp after compile has no effect). No model file changes.
"""
from typing import Callable

import mujoco
import numpy as np

from ..types import Observation
from .scene import ARM_JOINTS, SimScene

CONTROL_DT = 0.01     # s, as sim_node: 2 steps of 5 ms per joint_states message


class SimRobot:
    def __init__(self, scene: SimScene, gravcomp: bool = True):
        self._s = scene
        m = scene.model
        self.model = m                      # static kinematics, for IK; holds no state
        self.gravcomp = gravcomp
        self._dof = [m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS]
        self._finger = m.jnt_qposadr[m.joint("finger_joint1").id]
        self._substeps = max(1, round(CONTROL_DT / m.opt.timestep))
        self.hooks: list[Callable] = []     # evaluation only: f(model, data) after every mj_step
        # B1: a sensor model for tau_ext, f(time) -> (7,) Nm added to every reading; None = exact
        self.torque_noise: Callable[[float], np.ndarray] | None = None
        # B1 stage 3: an idealised fingertip sensor, per pad (normal, shear) in N; noise model
        # f(time) -> (2, 2) added to the reading, None = exact
        self._pads = [m.geom("left_finger_pad").id, m.geom("right_finger_pad").id]
        self._hand = m.body("hand").id
        self._f6 = np.zeros(6)
        self.tactile_noise: Callable[[float], np.ndarray] | None = None
        self.tactile3_noise: Callable[[float], np.ndarray] | None = None   # (2, 3), see tactile3

    # --- proprioception and sensing --------------------------------------------------------
    @property
    def time(self) -> float:
        return float(self._s.data.time)

    def q(self) -> np.ndarray:
        """7 arm joint positions."""
        return self._s.data.qpos[self._s._arm_qadr].copy()

    def external_torque(self) -> np.ndarray:
        """Estimated external joint torques, Nm (as the real Panda reports tau_ext): the actuator
        torque minus the model's gravity and Coriolis torque. Inertial torque is not removed, so
        it is only clean when the arm moves slowly."""
        d = self._s.data
        tau = d.qfrc_actuator[self._dof] + d.qfrc_applied[self._dof] - d.qfrc_bias[self._dof]
        if self.torque_noise is not None:
            tau = tau + self.torque_noise(float(d.time))
        return tau

    def tactile(self) -> np.ndarray:
        """(2, 2): per pad [left, right], [normal, shear] force in N, summed over that pad's
        contacts (mj_contactForce, contact frame). A simulated, idealised sensor (B1.md stage 3):
        it sees every contact on the pad, whatever it touches."""
        m, d = self._s.model, self._s.data
        out = np.zeros((2, 2))
        for i, c in enumerate(d.contact[:d.ncon]):
            for k, g in enumerate(self._pads):
                if c.geom1 == g or c.geom2 == g:
                    mujoco.mj_contactForce(m, d, i, self._f6)
                    out[k, 0] += abs(self._f6[0])
                    out[k, 1] += float(np.hypot(self._f6[1], self._f6[2]))
        if self.tactile_noise is not None:
            out = out + self.tactile_noise(float(d.time))
        return out

    def tactile3(self) -> np.ndarray:
        """(2, 3): per pad [left, right], the force the pad applies to what it touches, as a vector
        in the hand frame (ARM step 3 round 2, docs/arm/S3.md). A 3-axis pad sensor, simulated and
        idealised as tactile(); added beside it, which is kept as B1's sensor."""
        m, d = self._s.model, self._s.data
        out = np.zeros((2, 3))
        R_hand = d.xmat[self._hand].reshape(3, 3)
        for i, c in enumerate(d.contact[:d.ncon]):
            for k, g in enumerate(self._pads):
                if c.geom1 == g or c.geom2 == g:
                    mujoco.mj_contactForce(m, d, i, self._f6)
                    f = c.frame.reshape(3, 3).T @ self._f6[:3]      # on geom2, by geom1, world
                    out[k] += R_hand.T @ (f if c.geom1 == g else -f)
        if self.tactile3_noise is not None:
            out = out + self.tactile3_noise(float(d.time))
        return out

    def finger(self) -> float:
        """finger_joint1 position, m (0 closed, 0.04 open; each finger moves this much)."""
        return float(self._s.data.qpos[self._finger])

    def observe(self) -> Observation:
        return self._s.observe()

    # --- commands --------------------------------------------------------------------------
    def command(self, q_arm, grip: float) -> None:
        d = self._s.data
        d.ctrl[:7] = q_arm
        d.ctrl[7] = grip

    def hold_current(self, grip: float) -> None:
        """Command the present configuration (start of an episode)."""
        self.command(self.q(), grip)

    def open_fingers_now(self, opening: float = 0.04) -> None:
        """Start of an episode: fingers open, at rest (SimScene.reset leaves them as the keyframe)."""
        d = self._s.data
        d.qpos[self._finger] = opening
        d.qpos[self._s.model.jnt_qposadr[self._s.model.joint("finger_joint2").id]] = opening
        d.ctrl[7] = opening
        d.qvel[:] = 0
        mujoco.mj_forward(self._s.model, d)

    def tick(self) -> None:
        """Advance CONTROL_DT."""
        m, d = self._s.model, self._s.data
        for _ in range(self._substeps):
            if self.gravcomp:
                d.qfrc_applied[self._dof] = d.qfrc_bias[self._dof]
            mujoco.mj_step(m, d)
            for h in self.hooks:
                h(m, d)
