"""A2 criterion 7: same Observation and seed give bit-identical estimates."""
from panda_core.perception.model import load_reference
from panda_core.perception.pose import PoseConfig, PoseEstimator


def test_same_estimate_twice(scene):
    scene.reset(1001, "pre_grasp")
    obs = scene.observe()
    for init in ("plane_prior", "fpfh"):
        a = PoseEstimator(PoseConfig(init=init), load_reference("decimated")).estimate(obs)
        b = PoseEstimator(PoseConfig(init=init), load_reference("decimated")).estimate(obs)
        assert a.T_world_obj.tobytes() == b.T_world_obj.tobytes(), init
        assert a.confidence == b.confidence
