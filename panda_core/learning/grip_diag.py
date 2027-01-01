"""L2-D2: why the BC grip head fails (docs/L2_GRIP_FAILURE_ANALYSIS.md). No training.

One agent, always on the early_max_tare base (the expert's script, configuration and LiftLoad):
  handover  the expert's grip and trigger until the controller first enters phase `handover` (any
            attempt; "start" = from the first command), the policy's grip and trigger afterwards, for
            the rest of the can. The policy's trigger has the expert trigger's side effects (as
            L2-D's R3x). trig="expert" keeps the expert trigger throughout (L2-D's R1 when
            handover="start").
  delta     the expert's grip plus a constant offset (m), or a schedule delta(ctl, k) -> m (L2-G),
            clipped to [0, OPEN]; the expert trigger.
At every step but the episode's first the 21-value observation is read at the start of the step (as
every L2 and L2-D condition), the policy is evaluated on its window whether it acts or not, and the
expert's planned grip for that tick (`g_planned`, what the expert would command in this controller
state) is logged with the command actually sent.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..eval import crush
from ..sim.robot import CONTROL_DT
from ..sim.sort_scene import SortScene
from .demo import FEAT, MU, OPEN, read_obs

HANDOVERS = ("start", "DESCEND", "CLOSE", "SETTLE", "LIFT_SETTLE")


class GripProbeAgent:
    def __init__(self, pol=None, handover: str | None = None, trig: str = "bc", delta: float = 0.0, H: int = 10):
        assert handover is None or handover in HANDOVERS
        self.pol, self.handover, self.trig, self.delta, self.H = pol, handover, trig, delta, H
        self.started = False
        self.cans: list[dict] = []

    def attach(self, robot, ctl, can, task, kp, rec, close_at):
        L = dict(obs={}, act={}, plan={}, bc_on={}, queries=[], ctx={}, mass=float(can.mass), name=can.name)
        self.cans.append(L)
        st, cache, hist = dict(t0=None, bc=self.handover == "start"), {}, []
        lift = next(h for h in ctl.tick_hooks if isinstance(h, crush.LiftLoad))
        ctx_on = bool(getattr(self.pol, "needs_ctx", False))     # L2-F: phase and time in phase
        run = dict(key=None, t=None)

        def context(c):
            key = (c.state, c.attempt)
            if key != run["key"]:
                run["key"], run["t"] = key, c.robot.time
            return dict(state=c.state, elapsed=c.robot.time - run["t"])

        def observe(c):
            """The observation is read once per step; the policy is evaluated once per step, or, with
            a context, once per (step, controller state): the grip query after a state change (the
            trigger query ran before it) sees the new state, as the window of that step in training."""
            t = c.robot.time
            if t not in cache:
                k = int(round((t - st["t0"]) / CONTROL_DT))
                o = read_obs(c.robot)
                hist.append(o)
                L["obs"][k] = o
                cache.clear()
                cache[t] = dict(k=k, w=np.array(([hist[0]] * self.H + hist)[-self.H:]), a={})
            e = cache[t]
            cx = context(c) if ctx_on else None
            key = None if cx is None else cx["state"]
            if key not in e["a"]:
                e["a"][key] = None if self.pol is None else (self.pol(e["w"], cx) if ctx_on else self.pol(e["w"]))
            L["act"][e["k"]] = e["a"][key]
            if ctx_on:
                L["ctx"][e["k"]] = cx
            return e["k"], e["a"][key]

        def grip(c, g):
            if ctx_on:
                context(c)
            if st["t0"] is None:
                st["t0"] = c.robot.time
                if not self.started:                    # the episode's first command: no read
                    self.started = True
                    return None
            if self.handover is not None and not st["bc"] and c.state == self.handover:
                st["bc"] = True
            k, a = observe(c)
            L["plan"][k] = float(g)
            L["bc_on"][k] = st["bc"]
            if self.handover is None:
                if callable(self.delta):                # L2-G: a schedule delta(ctl, k) -> m
                    return float(np.clip(g + self.delta(c, k), 0.0, OPEN))
                return float(np.clip(g + self.delta, 0.0, OPEN)) if self.delta else None
            return float(np.clip(a[0], 0.0, OPEN)) if st["bc"] else None
        ctl.grip_controller = grip

        orig = ctl.lift_trigger

        def trig(c):
            k, a = observe(c)
            if self.handover is None or self.trig == "expert" or not st["bc"]:
                out = orig(c)                           # LiftLoad.trigger computes the load itself (once)
                m = float(np.mean(lift.loads[-crush.TRIGGER_N:])) if len(lift.loads) >= crush.TRIGGER_N else None
                L["queries"].append((k, c.attempt, m, out is not None, np.nan if a is None else a[1], 0))
                return out
            m = lift.load(c)                            # as L2-D's R3x: the load, logged, not acted on
            if m is not None:
                lift.m_peak = max(lift.m_peak, m)
            p = a[1]
            L["queries"].append((k, c.attempt, m, p > 0.5, p, 1))
            if p <= 0.5:
                return None
            rec.update(triggered=True, trigger_m=m, trigger_t=c.robot.time - c._t0, t_trigger=c.robot.time)
            c.cfg.empty_finger = 0.010
            return 0.0
        ctl.lift_trigger = trig


def run(seed: int, pol=None, handover=None, trig="bc", delta=0.0, mu: float = MU, post_hook=None):
    """One episode. Returns (rows, per-can arrays). Per step k of a can: obs (read at the start of
    step k), cmd (sent), plan (the expert's planned grip), bc_on, phase/attempt after the tick, pad
    (evaluation: total pad normal force on this can after the tick, N), act (policy grip, p).
    `post_hook(scene, ctl, i, agent)` (video, DAgger labels; reads MjData and the controller) runs after the bookkeeping."""
    agent = GripProbeAgent(pol, handover, trig, delta)
    frames: dict[int, dict] = {}
    meter = {}

    def fh(scene, ctl, i):                              # post-step bookkeeping; reads no sensor
        if ctl is None:
            return
        if "m" not in meter:
            meter["m"] = next(h for h in ctl.robot.hooks if isinstance(h, crush.PadForceMeter))
        f = frames.setdefault(i, dict(state=[], cmd=[], att=[], pad=[]))
        f["state"].append(ctl.state)
        f["cmd"].append(float(scene.data.ctrl[7]))
        f["att"].append(ctl.attempt)
        f["pad"].append(_pad_now(meter["m"], scene, i))
        if post_hook is not None:
            post_hook(scene, ctl, i, agent)

    name = "l2d2"

    def attach(*a):
        agent.attach(*a)
    attach.base = "early_max_tare"
    crush.EXTERNAL_ATTACH[name] = attach
    try:
        sc = SortScene()
        sc.set_can_friction(mu)
        r = crush.run_crush_episode(sc, seed, name, crush.CrushTask(crush.F_CRUSH_CRITERION), mu,
                                    crush.EVAL_CLEARANCE, crush.EVAL_AVOID, frame_hook=fh)
    finally:
        crush.EXTERNAL_ATTACH.pop(name, None)
    cans = []
    for i, L in enumerate(agent.cans):
        f = frames[i]
        n = len(f["state"])
        obs = np.full((n, FEAT), np.nan, np.float32)
        plan = np.full(n, np.nan, np.float32)
        act = np.full((n, 2), np.nan, np.float32)
        bc_on = np.zeros(n, bool)
        for k, o in L["obs"].items():
            if k < n:
                obs[k] = o
                plan[k] = L["plan"].get(k, np.nan)
                bc_on[k] = L["bc_on"].get(k, False)
                if L["act"][k] is not None:
                    act[k] = L["act"][k]
        q = L["queries"]
        cx_state = np.array([L["ctx"][k]["state"] if k in L["ctx"] else "" for k in range(n)])
        cx_el = np.array([L["ctx"][k]["elapsed"] if k in L["ctx"] else np.nan for k in range(n)])
        lift0 = [j for j in range(n) if f["state"][j] == "LIFT" and f["att"][j] == 0]
        cans.append(dict(
            name=L["name"], mass=L["mass"], obs=obs, cmd=np.array(f["cmd"], np.float32), plan=plan, act=act,
            bc_on=bc_on, phase=np.array(f["state"]), attempt=np.array(f["att"]), pad=np.array(f["pad"], np.float32),
            j_lift0=lift0[0] if lift0 else None, ctx_state=cx_state, ctx_elapsed=cx_el,
            q_k=np.array([x[0] for x in q], int), q_att=np.array([x[1] for x in q], int),
            q_m=np.array([np.nan if x[2] is None else x[2] for x in q], np.float32),
            q_fire=np.array([x[3] for x in q], bool), q_p=np.array([x[4] for x in q], np.float32),
            q_bc=np.array([x[5] for x in q], bool)))
    return r["cans"], cans


def _pad_now(meter, scene, i):
    """The pad normal force on can i at this moment (the meter keeps only the maximum): recomputed
    from the contacts the same way as PadForceMeter."""
    m, d = scene.model, scene.data
    tot = 0.0
    f6 = np.zeros(6)
    g_can = scene.can_geoms[i]
    for k, c in enumerate(d.contact[:d.ncon]):
        g1, g2 = c.geom1, c.geom2
        if (g1 == g_can and g2 in meter.fing) or (g2 == g_can and g1 in meter.fing):
            mujoco.mj_contactForce(m, d, k, f6)
            tot += abs(f6[0])
    return tot
