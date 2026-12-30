"""L1 (docs/track-c/L1.md): a general LLM as the real-time grip policy, with no VLA.

At three decision points per grasp attempt (D1 before closing, D2 1 cm into the lift, D3 before
transport) the LLM reads the pad forces and the torque-derived load as text and returns a grip force.
While it answers, the simulated robot holds still with its current grip for the measured latency.

The client is the standard library (urllib) on the OpenAI Responses API. The API key is read from
OPENAI_API_KEY at call time and is never written anywhere. Every answer is cached with its latency,
keyed by the request, so a replay reproduces a run at no cost; a ledger stops calls at COST_CAP_USD.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from ..control import Segment

MODEL = "gpt-6.3-astra"
EFFORT = "low"
MAX_OUTPUT_TOKENS = 2000
# $ per 1M tokens, third-party list prices for gpt-6.3-astra (Dec 2026; OpenAI's page not checked)
PRICE_IN, PRICE_CACHED, PRICE_OUT = 8.0, 0.40, 40.0
COST_CAP_USD = 5.0
RAMP_S = 0.5               # s: a new grip force is ramped to over this long
LIFT_PAUSE_M = 0.01        # m: D2 is asked this far into the lift
PAD_AVG_TICKS = 10         # pad forces in an observation: mean over the last 10 ticks (0.1 s)
LOAD_AVG_TICKS = 5         # load in an observation: mean of the last 5 estimates
ACTIVE = ("LLM_WAIT", "CLOSE", "SETTLE", "LIFT", "LIFT_SETTLE", "TRIGGER_TIGHTEN", "TRIGGER_SETTLE",
          "TIGHTEN", "TIGHTEN_SETTLE", "TRANSPORT", "PLACE", "PLACE_GUARDED")


class BudgetStop(Exception):
    pass


class CacheMiss(Exception):
    pass


class ApiError(Exception):
    pass


# --- prompt -------------------------------------------------------------------------------------
def system_prompt(f_crush: float, f_full: float, torque_sigma: float, pad_sigma: float) -> str:
    return f"""You are the grip controller of a simulated Franka Panda robot arm with a parallel two-finger gripper.
You decide, in the control loop, how hard the gripper squeezes. Motion (approach, lift, transport, place) is done for you.

TASK
Two drink cans that look identical stand on a table. The robot picks them up one at a time and puts each in a bin.
One can is empty and crushable: if the summed normal force of the two finger pads on it ever exceeds {f_crush:g} N,
it is crushed. The other can is full and cannot be crushed. You are not told which can is which, nor their masses.
The finger-can friction coefficient is unknown and lies between 0.2 and 1.0.
Score per can: placed in the bin +10; crushed -10; dropped or pushed off -5.
If the hand is found empty after closing or after the lift, the robot retries once (attempt 2).

DECISIONS (you are asked at each, per attempt)
D1: the open hand is around the can, before closing. Choose the squeeze to close with.
D2: 1 cm into the lift, the arm is paused. The can now hangs in the grip.
D3: lifted 10 cm and settled, before the transport to the bin (fast motion, accelerations up to several m/s^2).
The force you choose is held until your next decision, also during transport and placing.
While you are thinking, the real robot holds still with its current grip; your answer time is measured and spent.

SENSORS (all in SI units, with noise)
- finger_opening_m: each finger's position, 0 = fully closed, 0.04 = fully open.
- pads_N: per pad (left, right), the force the pad applies, in the hand frame: [x tangential, y normal (closing axis), z tangential].
  The hand's z axis points down, so a can pulled down by gravity appears as a pad force with negative z.
  Pad sensor noise: sigma {pad_sigma:g} N per axis; values are means over the last 0.1 s.
- load_kg: the load hanging on the hand, from the arm's joint torques (tared with the empty hand just before
  the grasp; the arm's own inertia and damping are removed). Joint torque noise: sigma {torque_sigma:g} Nm.
  It reads near 0 while the can stands on the table. Mean of the last 5 control ticks (0.05 s).
- A value is null when it is not available yet (before contact, or before the lift).

ACTION
Reply with one JSON object and nothing else:
{{"force_N": <number from 0 to {f_full:.0f}>, "reason": "<at most 25 words>"}}
force_N is the commanded squeeze (summed over both pads); {f_full:.0f} means fully closed, the strongest grip.
"""


def obs_text(d: dict) -> str:
    return json.dumps(d, separators=(",", ":"))


def parse_force(text: str | None, f_full: float) -> tuple[float | None, str]:
    """(force_N clipped to [0, f_full], reason), or (None, why) for an invalid answer."""
    if not text:
        return None, "empty answer"
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, "no JSON object"
    try:
        o = json.loads(m.group(0))
        f = float(o["force_N"])
    except (ValueError, KeyError, TypeError):
        return None, "bad JSON"
    if not np.isfinite(f):
        return None, "non-finite force"
    return float(np.clip(f, 0.0, f_full)), str(o.get("reason", ""))[:300]


# --- client -------------------------------------------------------------------------------------
class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {"total_usd": 0.0, "calls": 0}

    def add(self, usd: float):
        self.d["total_usd"] = round(self.d["total_usd"] + usd, 6)
        self.d["calls"] += 1
        self.path.write_text(json.dumps(self.d, indent=1))

    @property
    def total(self) -> float:
        return float(self.d["total_usd"])


def cost_usd(usage: dict) -> float:
    n_in = int(usage.get("input_tokens", 0))
    n_cached = int((usage.get("input_tokens_details") or {}).get("cached_tokens", 0))
    n_out = int(usage.get("output_tokens", 0))
    return ((n_in - n_cached) * PRICE_IN + n_cached * PRICE_CACHED + n_out * PRICE_OUT) / 1e6


def _http_post(body: dict) -> tuple[dict, float]:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ApiError("OPENAI_API_KEY not set")
    req = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        raise ApiError(f"HTTP {e.code}: {e.read()[:400].decode(errors='replace')}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise ApiError(f"network: {e}") from None
    return d, time.perf_counter() - t


def _output_text(d: dict) -> str:
    out = []
    for o in d.get("output", []):
        if o.get("type") == "message":
            out += [c.get("text", "") for c in o.get("content", []) if c.get("type") == "output_text"]
    return "".join(out)


class CachedClient:
    """ask(system, user) -> dict(text, latency_s, usage, cost_usd, status, cached). live=False: cache only."""

    def __init__(self, cache_path: Path, ledger_path: Path, live: bool, post=_http_post,
                 model: str = MODEL, effort: str = EFFORT, max_out: int = MAX_OUTPUT_TOKENS,
                 cap_usd: float = COST_CAP_USD):
        self.cache_path, self.live, self.post = Path(cache_path), live, post
        self.model, self.effort, self.max_out, self.cap = model, effort, max_out, cap_usd
        self.ledger = Ledger(ledger_path)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    self.cache[e["key"]] = e
        self.n_live = 0

    def key(self, system: str, user: str) -> str:
        return hashlib.sha256(json.dumps([self.model, self.effort, self.max_out, system, user]).encode()).hexdigest()

    def ask(self, system: str, user: str) -> dict:
        k = self.key(system, user)
        if k in self.cache:
            return dict(self.cache[k]["answer"], cached=True)
        if not self.live:
            raise CacheMiss(k)
        if self.ledger.total >= self.cap:
            raise BudgetStop(f"ledger at ${self.ledger.total:.4f} >= cap ${self.cap:.2f}")
        body = {"model": self.model, "instructions": system, "input": user, "store": False,
                "reasoning": {"effort": self.effort}, "max_output_tokens": self.max_out}
        d, lat = self.post(body)
        usage = d.get("usage") or {}
        c = cost_usd(usage)
        self.ledger.add(c)
        self.n_live += 1
        ans = dict(text=_output_text(d), latency_s=round(float(lat), 3), usage=usage, cost_usd=c,
                   status=d.get("status"), model=d.get("model"))
        e = dict(key=k, user=user, answer=ans)
        with self.cache_path.open("a") as f:
            f.write(json.dumps(e) + "\n")
        self.cache[k] = e
        return dict(ans, cached=False)


class FakeClient:
    """Tests: policy(obs_dict) -> answer text, with a fixed latency."""

    def __init__(self, policy, latency_s: float = 1.0):
        self.policy, self.latency = policy, latency_s

    def ask(self, system: str, user: str) -> dict:
        return dict(text=self.policy(json.loads(user)), latency_s=self.latency, usage={}, cost_usd=0.0,
                    status="completed", cached=False)


# --- the policy in the loop --------------------------------------------------------------------
def _target(finger: float, force: float, kp: float) -> float:
    return float(np.clip(finger - force / kp, 0.0, 0.04))


class LLMGrip:
    """Attaches to one can's PoseGrasp. rec gets the decisions and answers (for the run's rows)."""

    def __init__(self, client, system: str, rec: dict, can, kp: float, tare_s: float, lift_load):
        self.client, self.system, self.rec, self.can, self.kp = client, system, rec, can, kp
        self.tare_s, self.lift = tare_s, lift_load
        self.f_full = kp * can.radius
        self.decisions: list[dict] = []
        rec.update(llm_calls=0, llm_invalid=0, llm_latency_s=[], llm_cost_usd=0.0, llm_decisions=self.decisions)
        self.attempt = -1
        self._reset_attempt()

    def attach(self, ctl):
        ctl.cfg.tare_s = self.tare_s
        ctl.tick_hooks += [self.lift, self.hook]
        ctl.lift_trigger = self.d2
        ctl.after_lift = self.d3
        ctl.grip_controller = self.grip

    def _reset_attempt(self):
        self.f_cmd = 0.0
        self.cmd = None               # (t_start, g_from, g_to, ramp_s)
        self.pads, self.loads = [], []
        self.close_g = None
        self.asked = set()

    # observation pieces
    def _obs(self, ctl, decision: str) -> dict:
        r = ctl.robot
        pads = np.round(np.mean(self.pads[-PAD_AVG_TICKS:], 0), 2).tolist() if self.pads else None
        loads = [x for x in self.loads if x is not None]
        hist = [dict(attempt=d["attempt"] + 1, decision=d["decision"], force_N=d["force_N"]) for d in self.decisions
                if d["attempt"] < ctl.attempt]
        o = dict(decision=decision, attempt=ctl.attempt + 1, finger_opening_m=round(r.finger(), 4),
                 pads_N=pads,
                 load_kg=round(float(np.mean(loads[-LOAD_AVG_TICKS:])), 3) if len(loads) >= LOAD_AVG_TICKS else None,
                 current_force_N=round(self.f_cmd, 1))
        if decision == "D3" and loads:
            o["load_kg_range_during_lift"] = [round(min(loads), 3), round(max(loads), 3)]
        if hist:
            fail = [e["why"] for e in ctl.events if e["kind"] == "failure"]
            o["previous_attempts"] = dict(decisions=hist, outcome=f"hand found empty ({fail[-1] if fail else '?'})")
        return o

    def _ask(self, ctl, decision: str) -> tuple[float, float]:
        """(force_N, latency_s) for a decision; an invalid answer keeps the current force."""
        o = self._obs(ctl, decision)
        a = self.client.ask(self.system, obs_text(o))
        f, why = parse_force(a["text"], self.f_full)
        self.rec["llm_calls"] += 1
        self.rec["llm_latency_s"].append(a["latency_s"])
        self.rec["llm_cost_usd"] += a.get("cost_usd") or 0.0
        if f is None:
            self.rec["llm_invalid"] += 1
        self.decisions.append(dict(attempt=ctl.attempt, decision=decision, t=round(ctl.robot.time, 3), obs=o,
                                   force_N=f, reason=why, latency_s=a["latency_s"], status=a.get("status")))
        return (self.f_cmd if f is None else f), float(a["latency_s"])

    def _set(self, ctl, f: float, t_start: float, ramp: float, g_from: float):
        self.f_cmd = f
        g = 0.0 if f >= self.kp * min(ctl.robot.finger(), self.can.radius) - 1e-6 else \
            _target(min(ctl.robot.finger(), self.can.radius), f, self.kp)
        self.cmd = (t_start, g_from, g, ramp)
        r = self.can.radius            # empty: the finger got past halfway from the can surface to the target
        ctl.cfg.empty_finger = 0.010 if g <= 1e-4 else min(max(0.010, g + 0.5 * (r - g)), r - 0.002)
        return g

    def _g_now(self, t: float) -> float | None:
        if self.cmd is None:
            return None
        t0, g0, g1, ramp = self.cmd
        if t0 is None or t <= t0:            # None: the ramp starts when CLOSE begins
            return g0
        s = min(1.0, (t - t0) / ramp) if ramp > 0 else 1.0
        return g0 + s * (g1 - g0)

    # hooks
    def grip(self, ctl, g_planned):
        if ctl.state not in ACTIVE:
            return None
        if ctl.state == "CLOSE" and self.cmd is not None and self.cmd[0] is None:   # ramp starts with CLOSE
            t0, g0, g1, ramp = self.cmd
            self.cmd = (ctl.robot.time, g0, g1, ramp)
        g = self._g_now(ctl.robot.time)
        return g

    def hook(self, ctl):
        r = ctl.robot
        if ctl.attempt != self.attempt and ctl.state == "TO_ABOVE":
            self.attempt = ctl.attempt
            self._reset_attempt()
        if ctl.state in ACTIVE:
            self.pads.append(r.tactile3())
        if ctl.state in ACTIVE[3:] and self.lift.tare:          # from LIFT on: the load, once per tick
            self.loads.append(self.lift.load(ctl))
        # D1: at the end of DESCEND, the hand open around the can
        if ctl.state == "DESCEND" and "D1" not in self.asked and r.time - ctl._t0 >= ctl._seg.duration - 1e-9:
            self.asked.add("D1")
            f, lat = self._ask(ctl, "D1")
            q = ctl._seg.q1
            ctl._queue.insert(0, ("LLM_WAIT", Segment(q, q, ctl.cfg.open, ctl.cfg.open, lat, 0.0)))
            g = self._set(ctl, f, None, ctl.cfg.close_s, ctl.cfg.open)        # ramp over CLOSE
            ctl.cfg.closed = g

    def d2(self, ctl):
        if "D2" in self.asked:
            return None
        z = ctl.ik.fk(ctl.robot.q())[0][2]
        if z - ctl._grasp_p[2] < LIFT_PAUSE_M:
            return None
        self.asked.add("D2")
        g_cur = self._g_now(ctl.robot.time)
        f, lat = self._ask(ctl, "D2")
        g = self._set(ctl, f, ctl.robot.time + lat, RAMP_S, g_cur)
        ctl.tighten_s = lat + RAMP_S          # the machine's TRIGGER_TIGHTEN hold: wait, then ramp
        return g

    def d3(self, ctl):
        g_cur = self._g_now(ctl.robot.time)
        f, lat = self._ask(ctl, "D3")
        self.asked.add("D3")
        g = self._set(ctl, f, ctl.robot.time + lat, RAMP_S, g_cur)
        ctl.tighten_s = lat + RAMP_S          # TIGHTEN hold, then TIGHTEN_SETTLE, then transport
        self.rec.update(f_transport=f)
        return g
