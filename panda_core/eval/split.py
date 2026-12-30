"""R1 (docs/ros/R1.md): the crush-limit sort episode split into a simulator side and a controller
side that talk only through call(op, args) -> dict, with JSON-safe values. ROS 2 carries the calls
in ros/panda_core_ros; the tests call SimServer.handle directly.

SimServer owns MuJoCo: the scene, SimRobot, the seeded sensor noise and the evaluation meters.
The controller side runs the unchanged PoseGrasp and S3 strategy setup on a RemoteRobot, whose
readings come from the server. Noisy sensors are read on demand, in the controller's own order,
so the noise streams are drawn exactly as in run_crush_episode. The simulation advances only on a
"tick" call (lockstep), so message timing cannot change a result.

Not carried over: SlipLog (an evaluation-only diagnostic that reads MjData from a controller hook)
and the video frame hook. Neither affects control.
"""
from __future__ import annotations

import json

import mujoco
import numpy as np

from ..control import ArmIK
from ..grasp import GraspConfig, PoseGrasp
from ..sim import variants
from ..sim.robot import SimRobot
from ..sim.sort_scene import SortScene
from ..types import PoseEstimate
from . import crush
from .sort import NOSLIP, SCORE, SLOT_OFFSETS, STRONG, TARGET_BIN, _CONE, ContactMeter, classify, symmetric_gt


def _l(x):
    return np.asarray(x, float).tolist()


# --- simulator side ---------------------------------------------------------------------------
class SimServer:
    def __init__(self, scene: SortScene | None = None):
        self.scene = scene or SortScene()
        self.ik = ArmIK(self.scene.model)
        self.robot = None
        self.tick_hook = None          # f(robot) after every tick (ROS: publish /joint_states)

    def handle(self, op: str, a: dict) -> dict:
        return getattr(self, "op_" + op)(**a)

    def op_start(self, seed, mu, f_crush, avoid):
        s, m, grip = self.scene, self.scene.model, STRONG
        self._saved = (float(m.actuator_gainprm[variants.GRIPPER_ACTUATOR, 0]), m.opt.cone, m.opt.enableflags,
                       m.opt.impratio, m.opt.iterations, [int(m.geom_condim[g]) for g in s.can_geoms])
        s.set_can_friction(mu)
        m.opt.noslip_iterations = 0
        s.reset(seed, "home")
        m.opt.noslip_iterations = NOSLIP
        variants.set_gripper_gain(s, grip.kp)
        m.opt.cone = _CONE[grip.cone]
        if grip.multiccd:
            m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD
        m.opt.impratio = grip.impratio
        if grip.iterations is not None:
            m.opt.iterations = grip.iterations
        for g in s.can_geoms:
            m.geom_condim[g] = grip.can_condim
        self.robot = r = SimRobot(s)
        r.open_fingers_now()
        self.meter = ContactMeter(s)
        r.hooks.append(self.meter)
        self.pad = crush.PadForceMeter(s)
        r.hooks.append(self.pad)
        crush.install_noise(r, seed)
        self.f_crush, self.avoid, self.seed = f_crush, avoid, seed
        tb = s.bin(TARGET_BIN)
        return dict(time=r.time, q=_l(r.q()), finger=r.finger(), bin_centre=_l(tb.centre),
                    cans=[dict(name=c.name, radius=c.radius, height=c.height) for c in s.cans])

    def op_select(self, i):
        self.scene.select(i)
        self._est = symmetric_gt(self.scene, self.robot, self.ik, self.avoid)
        return {}

    def op_estimate(self, stamp):
        class _Obs:
            pass
        o = _Obs()
        o.stamp = stamp
        e = self._est(o)
        return dict(T=_l(e.T_world_obj), confidence=e.confidence, valid=e.valid, source=e.source, stamp=e.stamp)

    def op_tick(self, q, g):
        r = self.robot
        r.command(np.asarray(q, float), float(g))
        r.tick()
        if self.tick_hook is not None:
            self.tick_hook(r)
        return dict(time=r.time, q=_l(r.q()), finger=r.finger())

    def op_read(self, kind):
        r = self.robot
        return dict(v=_l({"tau": r.external_torque, "tactile": r.tactile, "tactile3": r.tactile3}[kind]()))

    def op_finish(self, rows):
        s, r = self.scene, self.robot
        r.hold_current(GraspConfig().open)
        for _ in range(100):                       # 1 s settle, hand open (run_episode)
            r.tick()
        tb = s.bin(TARGET_BIN)
        out = []
        for row in rows:
            i = [c.name for c in s.cans].index(row["can"])
            T = s.can_pose(i)
            o = classify(s, i)
            slot = np.asarray(tb.centre) + np.asarray(SLOT_OFFSETS[row["slot"]])
            f_peak = self.pad.f_max[i]
            crushed = bool(s.cans[i].mass < crush.M_CRUSHABLE and f_peak > self.f_crush)
            row = dict(row, mass_kg=s.cans[i].mass, outcome=o, score=SCORE[o],
                       tilt_deg=float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))),
                       slot_err_mm=1e3 * float(np.linalg.norm(T[:2, 3] - slot)), f_pad_max_N=f_peak,
                       crushed=crushed, outcome_s3="crushed" if crushed else o)
            row["score_s3"] = crush.SCORE[row["outcome_s3"]]
            out.append(row)
        unstable = bool(s.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        m = s.model
        kp0, cone0, en0, ir0, it0, cd0 = self._saved
        m.opt.noslip_iterations = 0
        variants.set_gripper_gain(s, kp0)
        m.opt.cone, m.opt.enableflags, m.opt.impratio, m.opt.iterations = cone0, en0, ir0, it0
        for g, c in zip(s.can_geoms, cd0):
            m.geom_condim[g] = c
        s.set_can_friction(1.0)
        return dict(cans=out, sim_unstable=unstable)


# --- controller side ----------------------------------------------------------------------------
class RemoteRobot:
    """The SimRobot interface PoseGrasp and the S3 strategies use, backed by call()."""

    def __init__(self, call, model, start: dict):
        self.call, self.model = call, model
        self._t, self._q, self._f = start["time"], np.asarray(start["q"]), start["finger"]
        self._cmd = (self._q.copy(), 0.04)
        self._cache = {}
        self.hooks = []                            # evaluation hooks live on the simulator side
        # the server installs the noise; a non-None value keeps make_setup from installing it here
        self.torque_noise = self.tactile_noise = self.tactile3_noise = "on the simulator side"

    @property
    def time(self) -> float:
        return float(self._t)

    def q(self):
        return self._q.copy()

    def finger(self) -> float:
        return float(self._f)

    def command(self, q_arm, grip: float):
        self._cmd = (np.asarray(q_arm, float).copy(), float(grip))

    def hold_current(self, grip: float):
        self.command(self.q(), grip)

    def tick(self):
        r = self.call("tick", dict(q=_l(self._cmd[0]), g=self._cmd[1]))
        self._t, self._q, self._f = r["time"], np.asarray(r["q"]), r["finger"]
        self._cache = {}

    def _read(self, kind):
        if kind not in self._cache:                # the noise is fixed per tick, so one read suffices
            self._cache[kind] = np.asarray(self.call("read", dict(kind=kind))["v"])
        return self._cache[kind].copy()

    def external_torque(self):
        return self._read("tau")

    def tactile(self):
        return self._read("tactile")

    def tactile3(self):
        return self._read("tactile3")

    def observe(self):
        class _Obs:                                # pose_gt: the image is not used
            pass
        o = _Obs()
        o.stamp = self.time
        return o


class _Can:
    def __init__(self, d):
        self.name, self.radius, self.height = d["name"], d["radius"], d["height"]
        self.mass = float("nan")                   # the controller is not told the mass


class _SceneInfo:
    def __init__(self, cans):
        self.cans = [_Can(c) for c in cans]


def run_split_episode(call, model, seed: int, mu: float, strategy: str, f_crush: float = crush.F_CRUSH_CRITERION,
                      clearance: float | None = crush.EVAL_CLEARANCE, avoid: bool = crush.EVAL_AVOID,
                      max_t_per_can: float = 60.0, on_state=None) -> dict:
    """The controller side of one episode: as run_crush_episode, with the simulator behind call()."""
    st = call("start", dict(seed=seed, mu=mu, f_crush=f_crush, avoid=avoid))
    robot = RemoteRobot(call, model, st)
    info = _SceneInfo(st["cans"])
    task = crush.CrushTask(f_crush)
    log: dict = {}
    inner = crush.make_setup(strategy, task, info, seed, mu, log)
    per_can = []
    for k, i in enumerate(range(len(info.cans))):
        call("select", dict(i=i))
        c = info.cans[i]
        ctl = PoseGrasp(robot, None, GraspConfig(object_top=c.height))

        def est(obs):
            e = call("estimate", dict(stamp=obs.stamp))
            return PoseEstimate(np.asarray(e["T"]), e["confidence"], e["valid"], e["source"], e["stamp"])
        ctl.estimate = est
        ctl.place_xy = np.asarray(st["bin_centre"]) + np.asarray(SLOT_OFFSETS[k])
        if clearance is not None:
            ctl.cfg.palm_clearance = clearance
            ctl.grasp_height = ctl.cfg.object_top + clearance - ctl.ik.palm_to_tcp
        inner(robot, ctl, i)
        if on_state is not None:
            last = {"s": None}

            def report(cc, i=i):
                if cc.state != last["s"]:
                    last["s"] = cc.state
                    on_state(i, cc.state, cc.robot.time)
            ctl.tick_hooks.append(report)
        ts = robot.time
        final = ctl.run(max_t_per_can)
        fails = [e["why"] for e in ctl.events if e["kind"] == "failure"]
        row = dict(can=c.name, final_state=final, attempts=ctl.attempt + 1, failures="|".join(fails),
                   time_s=robot.time - ts, slot=k)
        row.update({kk: v for kk, v in log.get(i, {}).items() if isinstance(v, (int, float, str, bool, type(None)))})
        per_can.append(row)
    res = call("finish", dict(rows=per_can))
    return dict(seed=seed, mu=mu, strategy=strategy, **res)


def json_call(server: SimServer):
    """In-process transport with a JSON round trip, as over ROS (tests)."""
    def call(op, a):
        return json.loads(json.dumps(server.handle(op, json.loads(json.dumps(a)))))
    return call
