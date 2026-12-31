"""L2: expert demonstrations and rollouts of grip policies on the crush-limit can sort.

Observation (what the controller can read; 21 values, read once per control tick at sim time t):
q (7, rad), finger (1, m), tau_ext (7, Nm, noise as S3), tactile3 (2 pads x 3, N, noise as S3).
For the command of step k the observation is the one read at the start of step k (after the
previous tick). Action of step k: the finger target (m) and, while LIFT is running, whether the
expert stops the lift to tighten (the lift trigger). The arm follows the expert's script.

The expert is early_max_tare. A recorder in a frame hook reads the same sensors at the same sim
times as the policies do in a rollout, so the noise streams are drawn identically in both, and a
rollout that replays the recorded actions reproduces the demonstration exactly (gate 2).
"""
from __future__ import annotations

import numpy as np

from ..eval import crush
from ..sim.robot import CONTROL_DT
from ..sim.sort_scene import SortScene

MU = 0.2
FEAT = 21
OPEN = 0.04


def read_obs(robot) -> np.ndarray:
    return np.r_[robot.q(), robot.finger(), robot.external_torque(), robot.tactile3().ravel()]


class Recorder:
    """frame_hook(scene, ctl, i): one row per control step, after its tick."""

    def __init__(self):
        self.cans: dict[int, dict] = {}

    def __call__(self, scene, ctl, i):
        if ctl is None:
            return
        c = self.cans.setdefault(i, dict(obs=[], grip=[], arm=[], phase=[], attempt=[], trig=[], t=[], t_lift0=None))
        c["obs"].append(read_obs(ctl.robot))
        c["grip"].append(float(scene.data.ctrl[7]))
        c["arm"].append(scene.data.ctrl[:7].copy())
        c["phase"].append(ctl.state)
        c["attempt"].append(ctl.attempt)
        c["trig"].append(bool(ctl._triggered))
        c["t"].append(ctl.robot.time)
        if ctl.state == "LIFT" and ctl.attempt == 0 and c["t_lift0"] is None:
            c["t_lift0"] = ctl.robot.time - 0.01        # the step's start


def _arrays(rec: Recorder):
    """Per can: obs_pre[k] (observation for the command of step k), grip[k], trig_label[k] (the
    expert has stopped to tighten before step k in this attempt), phase[k]. obs_pre[0] of the first
    can is not available (no read before the first step): NaN, and the window is invalid."""
    out, last = [], None
    for i in sorted(rec.cans):
        c = rec.cans[i]
        obs = np.array(c["obs"])
        pre = np.vstack([np.full((1, FEAT), np.nan) if last is None else last[None], obs[:-1]])
        trig = np.array(c["trig"], bool)
        att = np.array(c["attempt"])
        lab = np.r_[False, trig[:-1] & (att[:-1] == att[1:])]
        out.append(dict(obs_pre=pre, grip=np.array(c["grip"]), trig=lab, phase=np.array(c["phase"]),
                        attempt=att, arm=np.array(c["arm"]), t=np.array(c["t"]), t_lift0=c["t_lift0"]))
        last = obs[-1]
    return out


def _onsets(ctl_events):
    return [e["t"] for e in ctl_events if e["kind"] == "lift_trigger"]


def expert_episode(seed: int, mu: float = MU, record: bool = True) -> dict:
    sc = SortScene()
    sc.set_can_friction(mu)
    rec = Recorder()
    r = crush.run_crush_episode(sc, seed, "early_max_tare", crush.CrushTask(crush.F_CRUSH_CRITERION), mu,
                                crush.EVAL_CLEARANCE, crush.EVAL_AVOID, frame_hook=rec)
    cans = _arrays(rec)
    for k, c in enumerate(r["cans"]):
        c.update(t_lift0=cans[k]["t_lift0"], t_trigger=(cans[k]["t"][list(cans[k]["trig"]).index(True) - 1]
                                                       if cans[k]["trig"].any() else None))
    return dict(seed=seed, mu=mu, rows=r["cans"], cans=cans if record else None)


# --- rollouts -------------------------------------------------------------------------------------
class GripAgent:
    """Attached through crush.EXTERNAL_ATTACH. `act(window, k) -> (grip_m, p_trigger)`, window
    (H, FEAT); k is the step index within the can (replay uses it; a policy ignores it).
    The arm runs the expert's script with the expert's configuration; only the grip and the lift
    trigger come from the agent. The episode's first command is the machine's (open), with no read, as in the recording."""

    def __init__(self, act, H: int):
        self.act, self.H = act, H
        self.trace = []            # per can: obs_pre rows read in the rollout (gate 3)
        self.started = False

    def attach(self, robot, ctl, can, task, kp, rec, close_at):
        ctl.cfg.closed = close_at(task.f_gentle)        # as the expert (the agent overrides it)
        ctl.cfg.tare_s = crush.TARE_HOLD_S
        ctl.tighten_s = crush.TIGHTEN_S
        ctl.after_lift = lambda c: c.cfg.closed
        hist, cache, trace = [], {}, []
        self.trace.append(trace)
        st = dict(t_lift0=None, t0=None)

        def escalate(c):                                # the expert's retry configuration (empty check)
            if c.attempt > 0 and not rec.get("escalated"):
                c.cfg.closed, c.cfg.empty_finger = 0.0, 0.010
                rec["escalated"] = True
            if c.state == "LIFT" and c.attempt == 0 and st["t_lift0"] is None:
                st["t_lift0"] = c.robot.time - 0.01
                rec["t_lift0"] = st["t_lift0"]
        ctl.tick_hooks.append(escalate)

        def decide(c):
            t = c.robot.time
            if t not in cache:
                k = int(round((t - st["t0"]) / CONTROL_DT))
                o = read_obs(c.robot)
                trace.append((k, o))
                hist.append(o)
                w = np.array(([hist[0]] * self.H + hist)[-self.H:])
                cache.clear()
                cache[t] = self.act(w, k)
            return cache[t]

        def grip(c, g):
            if st["t0"] is None:
                st["t0"] = c.robot.time
                if not self.started:                    # the episode's first command: no read
                    self.started = True
                    return None
            return float(np.clip(decide(c)[0], 0.0, OPEN))

        def trigger(c):
            g, p = decide(c)
            if p > 0.5:
                rec["t_trigger"] = c.robot.time
                return float(np.clip(g, 0.0, OPEN))
            return None
        ctl.grip_controller = grip
        ctl.lift_trigger = trigger


class ReplayAct:
    """Recorded expert actions as an agent (gate 2): step k of can i gets grip[k]; the trigger query
    after step k (index k + 1) answers trig_label[k + 1]."""

    def __init__(self, cans):
        self.cans, self.i, self.missing = cans, -1, 0

    def new_can(self):
        self.i += 1

    def __call__(self, w, k):
        c = self.cans[self.i]
        if k >= len(c["grip"]):
            self.missing += 1
            k = len(c["grip"]) - 1
        return c["grip"][k], float(c["trig"][k])


def rollout(agent_factory, seed: int, mu: float = MU, name: str = "agent") -> dict:
    """One episode with a GripAgent. agent_factory() -> (GripAgent, on_new_can or None)."""
    agent, on_new = agent_factory()

    def attach(robot, ctl, can, task, kp, rec, close_at):
        if on_new is not None:
            on_new()
        agent.attach(robot, ctl, can, task, kp, rec, close_at)
    crush.EXTERNAL_ATTACH[name] = attach
    try:
        sc = SortScene()
        sc.set_can_friction(mu)
        r = crush.run_crush_episode(sc, seed, name, crush.CrushTask(crush.F_CRUSH_CRITERION), mu,
                                    crush.EVAL_CLEARANCE, crush.EVAL_AVOID)
    finally:
        crush.EXTERNAL_ATTACH.pop(name, None)
    return dict(seed=seed, mu=mu, rows=r["cans"], trace=agent.trace)
