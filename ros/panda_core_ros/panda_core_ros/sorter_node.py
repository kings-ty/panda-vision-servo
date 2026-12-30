"""R1 sorter_node: runs the unchanged PoseGrasp and S3 strategies (panda_core.eval.split) with the
simulator behind /sim/request -> /sim/response. Publishes /grasp_state on every state change and
/episode_result per episode; writes all rows to the `out` file (JSON)."""
import json
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from panda_core.eval.split import run_split_episode
from panda_core.sim.sort_scene import SortScene

from .sim_node import QOS


class SorterNode(Node):
    def __init__(self):
        super().__init__("sorter_node")
        self.declare_parameter("seed", 9600)
        self.declare_parameter("n", 10)
        self.declare_parameter("mu", 0.2)
        self.declare_parameter("strategies", "early_max_tare,fixed_gentle")
        self.declare_parameter("out", "/out/ros_rows.json")
        self.req = self.create_publisher(String, "/sim/request", QOS)
        self.create_subscription(String, "/sim/response", self._on_resp, QOS)
        self.state_pub = self.create_publisher(String, "/grasp_state", 10)
        self.result_pub = self.create_publisher(String, "/episode_result", 10)
        self._id, self._resp, self.n_calls = 0, {}, 0

    def _on_resp(self, msg):
        r = json.loads(msg.data)
        self._resp[r["id"]] = r

    def wait_for_sim(self):
        while self.req.get_subscription_count() == 0 or self.count_publishers("/sim/response") == 0:
            rclpy.spin_once(self, timeout_sec=0.1)
        time.sleep(0.5)

    def call(self, op, args):
        self._id += 1
        i = self._id
        self.req.publish(String(data=json.dumps(dict(id=i, op=op, args=args))))
        while i not in self._resp:
            rclpy.spin_once(self, timeout_sec=5.0)
        r = self._resp.pop(i)
        self.n_calls += 1
        if "error" in r:
            raise RuntimeError(f"sim_node: {op}: {r['error']}")
        return r["r"]

    def on_state(self, i, state, t):
        self.state_pub.publish(String(data=json.dumps(dict(can=i, state=state, t=t))))

    def run(self):
        p = lambda k: self.get_parameter(k).value
        s0, n = int(p("seed")), int(p("n"))
        mu, strategies = float(p("mu")), p("strategies").split(",")
        model = SortScene().model                  # static description only (kinematics for IK)
        self.wait_for_sim()
        rows, t0 = [], time.perf_counter()
        for st in strategies:
            for seed in range(s0, s0 + n):
                w = time.perf_counter()
                r = run_split_episode(self.call, model, seed, mu, st, on_state=self.on_state)
                for c in r["cans"]:
                    rows.append(dict(strategy=st, seed=seed, mu=mu, sim_unstable=r["sim_unstable"],
                                     wall_s=time.perf_counter() - w, **c))
                self.result_pub.publish(String(data=json.dumps(dict(strategy=st, seed=seed, mu=mu, cans=[
                    dict(can=c["can"], outcome=c["outcome_s3"], attempts=c["attempts"]) for c in r["cans"]]))))
                self.get_logger().info(f"{st} {seed}: {[(c['can'], c['outcome_s3']) for c in r['cans']]}")
        with open(p("out"), "w") as f:
            json.dump(dict(rows=rows, calls=self.n_calls, wall_s=time.perf_counter() - t0), f)
        self.call("shutdown", {})


def main():
    rclpy.init()
    n = SorterNode()
    try:
        n.run()
    finally:
        n.destroy_node()
        rclpy.shutdown()
