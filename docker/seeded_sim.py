"""sim_node with a different start state: the original SimNode, then the full MuJoCo state
(qpos, qvel, ctrl) from a JSON file, as panda_core's SimScene.reset(seed) + open_fingers_now()
left it on the host. Nothing else changes. Usage (ROS args as for sim_node):
    python3 seeded_sim.py STATE_JSON --ros-args -p workspace:=/ws -p headless:=true ...
"""
import json
import sys

import mujoco
import rclpy
from panda_vision_servo.sim_node import SimNode


def main():
    state = json.load(open(sys.argv[1]))
    rclpy.init(args=sys.argv[2:])
    node = SimNode()
    m, d = node.model, node.data
    assert (m.nq, m.nv, m.nu) == tuple(state["dims"]), "model differs from the host's"
    d.qpos[:] = state["qpos"]
    d.qvel[:] = state["qvel"]
    d.ctrl[:] = state["ctrl"]
    d.time = 0.0
    mujoco.mj_forward(m, d)
    node.get_logger().info(f"seeded state {state['name']} loaded")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
