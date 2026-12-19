"""A1 criterion 5: ground truth cannot reach perception."""
import ast
import dataclasses
from pathlib import Path

import numpy as np

import panda_core
from panda_core.types import Observation

ALLOWED = {"rgb", "depth", "intrinsics", "T_world_cam", "q", "stamp"}


def test_observation_fields():
    assert {f.name for f in dataclasses.fields(Observation)} == ALLOWED


def test_observation_values_hold_no_sim_objects(scene):
    scene.reset(0)
    obs = scene.observe()
    for f in dataclasses.fields(obs):
        val = getattr(obs, f.name)
        assert type(val).__module__.split(".")[0] not in {"mujoco"}, f.name
        if isinstance(val, np.ndarray):   # copies, not views into MjData
            for buf in (scene.data.qpos, scene.data.xpos, scene.data.xmat, scene.data.cam_xpos):
                assert not np.shares_memory(val, buf), f.name

def test_perception_imports_no_ground_truth():
    pkg = Path(panda_core.__file__).parent / "perception"
    banned = ("panda_core.sim", "panda_core.checks", "panda_core.eval", "mujoco")
    for py in pkg.rglob("*.py"):
        for node in ast.walk(ast.parse(py.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level:  # relative import inside panda_core.perception
                    mod = "panda_core." + ("perception." if node.level == 1 else "") + mod
                names = [mod]
            for n in names:
                assert not n.startswith(banned), f"{py.name} imports {n}"


def test_estimate_takes_only_an_observation():
    import inspect

    from panda_core.perception.pose import PoseEstimator
    params = list(inspect.signature(PoseEstimator.estimate).parameters)
    assert params == ["self", "obs"]
