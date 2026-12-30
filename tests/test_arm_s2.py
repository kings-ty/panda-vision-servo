"""ARM-style step 2 (docs/arm/S2.md): grip settings are applied per episode and restored."""
import mujoco
import numpy as np

from panda_core.eval.sort import STEP1, STRONG, floor_kind, run_episode
from panda_core.sim import variants
from panda_core.sim.sort_scene import SortScene


def _opts(s):
    m = s.model
    return (float(m.actuator_gainprm[variants.GRIPPER_ACTUATOR, 0]), int(m.opt.cone), int(m.opt.enableflags),
            float(m.opt.impratio), int(m.opt.iterations), tuple(int(m.geom_condim[g]) for g in s.can_geoms))


def test_strong_grip_is_restored_and_start_layout_unchanged():
    s = SortScene()
    before = _opts(s)
    s.reset(9000)
    start = [s.can_pose(i).copy() for i in range(2)]
    seen = {}
    run_episode(s, 9000, grip=STRONG, max_t_per_can=0.5,
                frame_hook=lambda sc, c, i: seen.setdefault("o", _opts(sc)))
    assert seen["o"][0] == STRONG.kp and seen["o"][1] == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert seen["o"][2] & mujoco.mjtEnableBit.mjENBL_MULTICCD and seen["o"][5] == (6, 6)
    assert _opts(s) == before
    s.reset(9000)
    assert all(np.allclose(x, s.can_pose(i)) for i, x in enumerate(start))


def test_step1_grip_is_the_loaded_model():
    s = SortScene()
    k = _opts(s)
    assert k[0] == STEP1.kp and k[1] == mujoco.mjtCone.mjCONE_PYRAMIDAL and k[5] == (3, 3)
    assert not k[2] & mujoco.mjtEnableBit.mjENBL_MULTICCD


def test_floor_kind():
    assert floor_kind(True) == "dropped" and floor_kind(False) == "displaced"
