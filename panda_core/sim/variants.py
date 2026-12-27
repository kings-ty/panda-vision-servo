"""Object variants for Track B (docs/track-b/B1.md): same mesh and look, different physics.

Changes are made on the compiled model of one SimScene, never on a model file. Call before
scene.reset(seed), so the object settles with its new mass.
"""
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Nominal:
    mass: float
    inertia: tuple


def nominal(scene) -> Nominal:
    """The object's mass and inertia as loaded (stored once on the scene)."""
    if not hasattr(scene, "_b1_nominal"):
        b = scene.object_body
        scene._b1_nominal = Nominal(float(scene.model.body_mass[b]),
                                    tuple(float(x) for x in scene.model.body_inertia[b]))
    return scene._b1_nominal


def set_object_mass(scene, mass: float) -> None:
    """Set the object's mass; inertia scales with it (same shape, uniform density)."""
    if not mass > 0:
        raise ValueError(f"mass must be positive, got {mass}")
    nom = nominal(scene)
    m, b = scene.model, scene.object_body
    m.body_mass[b] = mass
    m.body_inertia[b] = np.asarray(nom.inertia) * (mass / nom.mass)
    # mj_setConst recomputes subtree masses and the solver's inverse weights, but it also
    # overwrites m.stat (extent, centre), which the XML fixes and the renderer uses for
    # shadows: RGB then changes with mass though the scene does not. Keep m.stat as loaded.
    stat = {k: np.copy(getattr(m.stat, k)) for k in ("extent", "center", "meaninertia",
                                                     "meanmass", "meansize")}
    mujoco.mj_setConst(m, scene.data)
    for k, v in stat.items():
        setattr(m.stat, k, v)


def object_mass(scene) -> float:
    return float(scene.model.body_mass[scene.object_body])


def sample_mass(seed: int, lo: float, hi: float) -> float:
    """A seed's mass from its own RNG stream, separate from the scene's pose stream."""
    return float(np.random.default_rng([seed, 0xB1]).uniform(lo, hi))


GRIPPER_ACTUATOR = 7        # actuator8: position servo on finger_joint1, kp 350 N/m as loaded


def set_gripper_gain(scene, kp: float) -> None:
    """Gripper position-servo stiffness, N/m. Grip force on an object is about kp times how far
    the closing target lies past the contact, so this sets the reachable grip force."""
    m, a = scene.model, GRIPPER_ACTUATOR
    m.actuator_gainprm[a, 0] = kp
    m.actuator_biasprm[a, 1] = -kp


def grip_geoms(scene) -> list[int]:
    """Colliding geoms of the two fingers and the object."""
    m = scene.model
    bodies = {m.body("left_finger").id, m.body("right_finger").id, scene.object_body}
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_contype[g]]


def set_grip_friction(scene, mu: float) -> None:
    """Sliding friction of the finger-object contact. MuJoCo combines a pair by the larger of
    the two geoms' values, so both sides are set. The floor keeps 1.0, so object-floor and
    finger-floor contacts are unchanged (max(mu, 1.0) = 1.0 for mu <= 1)."""
    if not 0 < mu <= 1.0:
        raise ValueError(f"mu must be in (0, 1], got {mu}")
    for g in grip_geoms(scene):
        scene.model.geom_friction[g, 0] = mu
