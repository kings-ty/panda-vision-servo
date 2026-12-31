"""L2-D: closed-loop diagnosis of the L2 pilot checkpoints (docs/L2_DIAGNOSIS.md).

Conditions, per can. The arm always follows the expert's script.
  R0   expert grip + expert trigger   base early_max_tare; the agent only reads the observation
  R1   BC grip     + expert trigger   base early_max_tare; grip_controller returns the policy grip
  R2   expert grip + BC trigger       base early_max_tare; grip_controller returns None (the expert's
                                      planned grip); lift_trigger = policy p > 0.5, with the expert
                                      trigger's side effects (rec.triggered, empty_finger 0.010, target 0.0)
  R3   BC grip     + BC trigger       the pilot's GripAgent wiring, unchanged (gate: rows = pilot rows)
  R3x  BC grip     + BC trigger       base early_max_tare; grip as R1, trigger as R2
  R4   fixed_gentle, R5 fixed_max     built-in strategies; the agent only reads the observation

Every condition reads the 21-value observation at the start of every step but the episode's first,
as the recorder and GripAgent do, so the sensor-noise streams are drawn at the same sim times
(exogenous randomness is shared until the states differ). Where the expert's load estimate exists
(LiftLoad, torque, tared in TARE) its value and decision are logged at every trigger query, also
where the policy decides (a shadow copy in R3): the expert's decision on the condition's own state.
"""
from __future__ import annotations

import numpy as np

from ..eval import crush
from ..sim.robot import CONTROL_DT
from ..sim.sort_scene import SortScene
from .demo import FEAT, MU, OPEN, read_obs

COND = {
    "R0": dict(base="early_max_tare", grip="expert", trig="expert"),
    "R1": dict(base="early_max_tare", grip="bc", trig="expert"),
    "R2": dict(base="early_max_tare", grip="expert", trig="bc_expert"),
    "R3": dict(base=None, grip="bc", trig="bc_agent"),
    "R3x": dict(base="early_max_tare", grip="bc", trig="bc_expert"),
    "R4": dict(base="fixed_gentle", grip="expert", trig="none"),
    "R5": dict(base="fixed_max", grip="expert", trig="none"),
}
BC_CONDS = ("R1", "R2", "R3", "R3x")
M_TH = crush.M_TRIGGER_TARE


class DiagAgent:
    def __init__(self, cond: str, pol=None, H: int = 10):
        self.cond, self.c, self.pol, self.H = cond, COND[cond], pol, H
        self.started = False
        self.cans: list[dict] = []

    def attach(self, robot, ctl, can, task, kp, rec, close_at):
        L = dict(obs={}, act={}, queries=[], mass=float(can.mass), name=can.name)
        self.cans.append(L)
        st, cache, hist = dict(t0=None), {}, []
        if self.c["base"] is None:                     # R3: demo.GripAgent.attach, as in the pilot
            ctl.cfg.closed = close_at(task.f_gentle)
            ctl.cfg.tare_s = crush.TARE_HOLD_S
            ctl.tighten_s = crush.TIGHTEN_S
            ctl.after_lift = lambda c: c.cfg.closed

            def escalate(c):
                if c.attempt > 0 and not rec.get("escalated"):
                    c.cfg.closed, c.cfg.empty_finger = 0.0, 0.010
                    rec["escalated"] = True
            ctl.tick_hooks.append(escalate)
            lift = crush.LiftLoad({}, mode="torque", tare_state="TARE")      # shadow: logged only
            ctl.tick_hooks.append(lift)
        else:
            lift = next((h for h in ctl.tick_hooks if isinstance(h, crush.LiftLoad)), None)

        def observe(c):
            t = c.robot.time
            if t not in cache:
                k = int(round((t - st["t0"]) / CONTROL_DT))
                o = read_obs(c.robot)
                hist.append(o)
                L["obs"][k] = o
                a = None
                if self.pol is not None:
                    a = self.pol(np.array(([hist[0]] * self.H + hist)[-self.H:]))
                    L["act"][k] = a
                cache.clear()
                cache[t] = (k, a)
            return cache[t]

        def grip(c, g):
            if st["t0"] is None:
                st["t0"] = c.robot.time
                if not self.started:                    # the episode's first command: no read
                    self.started = True
                    return None
            k, a = observe(c)
            return float(np.clip(a[0], 0.0, OPEN)) if self.c["grip"] == "bc" else None
        ctl.grip_controller = grip

        def shadow(c):
            return lift.load(c) if lift is not None else None

        if self.c["trig"] == "expert":
            orig = ctl.lift_trigger

            def trig(c):
                k, a = observe(c)
                out = orig(c)                           # LiftLoad.trigger computes the load itself
                m = float(np.mean(lift.loads[-crush.TRIGGER_N:])) if len(lift.loads) >= crush.TRIGGER_N else None
                L["queries"].append((k, c.attempt, m, out is not None, None if a is None else a[1]))
                return out
            ctl.lift_trigger = trig
        elif self.c["trig"] == "bc_agent":              # GripAgent.trigger
            def trig(c):
                k, (g, p) = observe(c)
                m = shadow(c)
                L["queries"].append((k, c.attempt, m, p > 0.5, p))
                if p > 0.5:
                    rec["t_trigger"] = c.robot.time
                    return float(np.clip(g, 0.0, OPEN))
                return None
            ctl.lift_trigger = trig
        elif self.c["trig"] == "bc_expert":             # the policy decides; the effects are the expert's
            def trig(c):
                k, (g, p) = observe(c)
                m = shadow(c)
                if m is not None:
                    lift.m_peak = max(lift.m_peak, m)
                L["queries"].append((k, c.attempt, m, p > 0.5, p))
                if p <= 0.5:
                    return None
                rec.update(triggered=True, trigger_m=m, trigger_t=c.robot.time - c._t0, t_trigger=c.robot.time)
                c.cfg.empty_finger = 0.010
                return 0.0
            ctl.lift_trigger = trig


def run(cond: str, seed: int, pol=None, mu: float = MU):
    """One episode. Returns (rows, per-can arrays)."""
    agent = DiagAgent(cond, pol)
    frames: dict[int, dict] = {}

    def fh(scene, ctl, i):                              # post-step bookkeeping; reads no sensor
        if ctl is None:
            return
        f = frames.setdefault(i, dict(state=[], trig=[], cmd=[], att=[]))
        f["state"].append(ctl.state)
        f["trig"].append(bool(ctl._triggered))
        f["cmd"].append(float(scene.data.ctrl[7]))
        f["att"].append(ctl.attempt)

    name = f"l2d_{cond}"

    def attach(*a):
        agent.attach(*a)
    attach.base = COND[cond]["base"]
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
        for k, o in L["obs"].items():
            if k < n:
                obs[k] = o
        att = np.array(f["att"])
        trig_post = np.array(f["trig"], bool)
        lift0 = [j for j in range(n) if f["state"][j] == "LIFT" and att[j] == 0]
        q = L["queries"]
        cans.append(dict(
            name=L["name"], mass=L["mass"], obs=obs, cmd=np.array(f["cmd"], np.float32), phase=np.array(f["state"]),
            attempt=att, label=np.r_[False, trig_post[:-1] & (att[:-1] == att[1:])],   # as the training label
            j_lift0=lift0[0] if lift0 else None,
            q_k=np.array([x[0] for x in q], int), q_att=np.array([x[1] for x in q], int),
            q_m=np.array([np.nan if x[2] is None else x[2] for x in q], np.float32),
            q_fire=np.array([x[3] for x in q], bool),
            q_p=np.array([np.nan if x[4] is None else x[4] for x in q], np.float32)))
    return r["cans"], cans


# --- offline policy evaluation on logged observations --------------------------------------------------
def windows(obs: np.ndarray, H: int = 10):
    """(ks, X): the policy input for every step k with a reading, as GripAgent builds it (history
    clipped to the can's first reading)."""
    ks = np.where(~np.isnan(obs[:, 0]))[0]
    if len(ks) == 0:
        return ks, np.zeros((0, H, FEAT), np.float32)
    k0 = ks[0]
    idx = np.clip(ks[:, None] + np.arange(-H + 1, 1)[None], k0, None)
    return ks, obs[idx]


def forward(pol, X: np.ndarray):
    """Batched NumpyPolicy: (grip m, p_trigger) for windows X (n, H, FEAT)."""
    x = ((X.astype(np.float32) - pol.norm.mean) / pol.norm.std).reshape(len(X), -1)
    for i in range(2):
        x = np.maximum(x @ pol.W[i] + pol.b[i], 0)
    y = x @ pol.W[2] + pol.b[2]
    g = np.clip(y[:, 0] * pol.norm.g_std + pol.norm.g_mean, 0.0, OPEN)
    return g, 1 / (1 + np.exp(-y[:, 1].astype(np.float64)))


def features(obs: np.ndarray, cmd: np.ndarray):
    """Per-step sensor/action features for the distribution comparison."""
    tac = np.linalg.norm(obs[:, 15:21].reshape(-1, 2, 3), axis=2).sum(1)
    return dict(tactile_N=tac, tau_norm_Nm=np.linalg.norm(obs[:, 8:15], axis=1), finger_m=obs[:, 7], grip_cmd_m=cmd)


BINS = dict(tactile_N=np.linspace(0, 200, 81), tau_norm_Nm=np.linspace(0, 60, 61), finger_m=np.linspace(0, 0.045, 46),
            grip_cmd_m=np.linspace(0, 0.045, 46), load_kg=np.linspace(-0.5, 2.0, 51))
