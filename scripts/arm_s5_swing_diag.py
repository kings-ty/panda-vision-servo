"""S5b follow-up (docs/arm/S5.md): does the pick order cause the can swing at mu 0.3?

Reruns the S5b evaluation seeds 9700-9799 at mu 0.3 with per-tick logging of the two cans, once in
the S5b pick order and once with only the two cans' places in the order swapped. Nothing is tuned.

    python scripts/arm_s5_swing_diag.py
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panda_core.pool import POOL_INCIDENTS, POOL_RETRIES, run_pool  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

MU = 0.3
SEEDS = (9700, 100)
SWING_DEG = 90.0          # S5b: a can that turned past this in the hand "swung"
ONSET_DEG = 10.0          # crush.TILT_DEG: first tick of the swing
PRE_S = 0.1               # also log this long before the onset
_SCENE = None


def swap_cans(scene, order):
    """Swap the places of the two cans in the pick order; everything else stays."""
    cans = [k for k, i in enumerate(order) if scene.cans[i].kind == "can"]
    o = list(order)
    if len(cans) == 2:
        a, b = cans
        o[a], o[b] = o[b], o[a]
    return o


class CanRecorder:
    """Evaluation (MjData), a frame_hook: per-tick values for each can while it is the target."""

    def __init__(self, scene):
        m = scene.model
        self.s = scene
        self.hand = m.body("hand").id
        self.fl, self.fr = m.body("left_finger").id, m.body("right_finger").id
        self.gbody = {g: int(m.geom_bodyid[g]) for g in range(m.ngeom)}
        self.cang = {g: i for i, g in enumerate(scene.can_geoms)}
        self.tr: dict[int, list] = {}
        self.ctl: dict[int, object] = {}
        self.ref: dict[int, float] = {}
        self._f = np.zeros(6)

    def pads(self, i):
        m, d = self.s.model, self.s.data
        out = dict(fn_l=0.0, fn_r=0.0, ft_l=0.0, ft_r=0.0)
        zs, ws = [], []
        for k, c in enumerate(d.contact[:d.ncon]):
            g1, g2 = c.geom1, c.geom2
            if self.cang.get(g1) == i:
                other = self.gbody[g2]
            elif self.cang.get(g2) == i:
                other = self.gbody[g1]
            else:
                continue
            if other not in (self.fl, self.fr):
                continue
            mujoco.mj_contactForce(m, d, k, self._f)
            side = "l" if other == self.fl else "r"
            fn, ft = abs(float(self._f[0])), float(np.hypot(self._f[1], self._f[2]))
            out["fn_" + side] += fn
            out["ft_" + side] += ft
            zs.append(float(c.pos[2]))
            ws.append(fn)
        out["pad_z"] = float(np.average(zs, weights=ws)) if ws and sum(ws) > 0 else np.nan
        return out

    def __call__(self, scene, ctl, i):
        if ctl is None or scene.cans[i].kind != "can":
            return
        d = scene.data
        self.ctl[i] = ctl
        cb = scene.can_bodies[i]
        rel = float(d.xpos[self.hand, 2] - d.xpos[cb, 2])
        if ctl.state == "CLOSE":
            self.ref.pop(i, None)
        elif ctl.state == "LIFT" and i not in self.ref:
            self.ref[i] = rel
        zc = d.xmat[cb].reshape(3, 3)[:, 2]
        zh = -d.xmat[self.hand].reshape(3, 3)[:, 2]
        p = self.pads(i)
        self.tr.setdefault(i, []).append(dict(
            t=float(d.time), state=ctl.state, attempt=ctl.attempt,
            tilt=float(np.degrees(np.arccos(np.clip(zc @ zh, -1, 1)))),
            slide_mm=1e3 * (rel - self.ref[i]) if i in self.ref else np.nan,
            grip_cmd=float(d.ctrl[7]), finger=float(d.qpos[scene.model.joint("finger_joint1").qposadr[0]]),
            hand=d.xpos[self.hand].copy(), R_hand=d.xmat[self.hand].reshape(3, 3).copy(), can_z=float(d.xpos[cb, 2]),
            com_minus_pad_mm=1e3 * (float(d.xipos[cb, 2]) - p["pad_z"]), **p))


HELD = ("LIFT", "LIFT_SETTLE", "TRIGGER_TIGHTEN", "TRIGGER_SETTLE", "TIGHTEN", "TIGHTEN_SETTLE",
        "TRANSPORT", "PLACE")
SNAP = ("state", "tilt", "slide_mm", "grip_cmd", "finger", "fn_l", "fn_r", "ft_l", "ft_r", "com_minus_pad_mm")


def snap(r, pre):
    return {f"{pre}_{k}": (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in SNAP}


def summarize(rec, i):
    tr, ctl = rec.tr.get(i, []), rec.ctl.get(i)
    out = {}
    held = [k for k, r in enumerate(tr) if r["state"] in HELD and r["attempt"] == tr[-1]["attempt"]]
    if not held:
        return out
    tp = [k for k in held if tr[k]["state"] == "TRANSPORT"]
    if tp:
        out.update(snap(tr[tp[0]], "ts"))
        h = np.array([tr[k]["hand"] for k in tp])
        dt = np.diff([tr[k]["t"] for k in tp]).mean() if len(tp) > 2 else 0.01
        if len(h) > 4:
            a = np.gradient(np.gradient(h, dt, axis=0), dt, axis=0)
            out["ts_a_peak_meas"] = round(float(np.linalg.norm(a[2:-2], axis=1).max()), 3)
        out["ts_transport_dist_m"] = round(float(np.linalg.norm(h[-1, :2] - h[0, :2])), 4)
        # before the swing: hand acceleration in the hand frame (x, y = closing axis, z) and angular
        # rate, from the transport start to the tilt onset (or the whole transport without one)
        on_k = next((k for k in tp if tr[k]["tilt"] > ONSET_DEG), None)
        end = tp.index(on_k) + 1 if on_k is not None else len(tp)
        if len(h) > 4 and end > 4:
            a = np.gradient(np.gradient(h, dt, axis=0), dt, axis=0)[:end]
            R = np.array([tr[k]["R_hand"] for k in tp])
            ah = np.einsum("kji,kj->ki", R[:end], a)           # world -> hand frame
            for j, ax in enumerate("xyz"):
                out[f"pre_a_hand_{ax}_peak"] = round(float(np.abs(ah[2:-2, j]).max()), 3)
            w = []
            for k in range(1, len(R)):
                dR = R[k] @ R[k - 1].T
                w.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))) / dt)
            out["pre_hand_rate_peak_dps"] = round(float(max(w[:max(end - 1, 1)])), 2)
            out["ts_closing_axis_yaw_deg"] = round(float(np.degrees(np.arctan2(R[0, 1, 1], R[0, 0, 1]))), 1)
            v = h[-1, :2] - h[0, :2]
            out["ts_move_vs_closing_deg"] = round(float(np.degrees(np.arccos(abs(v @ R[0, :2, 1]) / (np.linalg.norm(v) * np.linalg.norm(R[0, :2, 1]) + 1e-12)))), 1)
        out["ts_hand_z"] = round(float(h[0, 2]), 4)
        out["ts_fn_mean"] = round(float(np.mean([tr[k]["fn_l"] + tr[k]["fn_r"] for k in tp])), 3)
    on = [k for k in held if tr[k]["tilt"] > ONSET_DEG]
    if on:
        k0 = on[0]
        out.update(snap(tr[k0], "on"))
        out["on_t_in_state_s"] = round(tr[k0]["t"] - next(tr[k]["t"] for k in held if tr[k]["state"] == tr[k0]["state"]), 3)
        kp = max(held[0], k0 - int(round(PRE_S / 0.01)))
        out.update(snap(tr[kp], "pre"))
    lift0 = next((tr[k] for k in held if tr[k]["state"] == "LIFT"), None)
    if lift0 is not None:
        out["grip_hand_minus_can_mm"] = round(1e3 * (lift0["hand"][2] - lift0["can_z"]), 2)
    if ctl is not None:
        out["cfg_lift_m"] = round(float(ctl.cfg.lift), 4)
        out["place_mode"] = ctl.cfg.place_mode
    out["tilt_max"] = round(max(tr[k]["tilt"] for k in held), 1)
    return out


def _task(args):
    global _SCENE
    swapped, seed = args
    from panda_core.eval import mixed
    if _SCENE is None:
        _SCENE = mixed.make_scene()
    rec = CanRecorder(_SCENE)
    r = mixed.run_mixed_episode(_SCENE, seed, MU, frame_hook=rec, order_fn=swap_cans if swapped else None)
    rows = []
    for i, o in enumerate(r["objects"]):
        if o["kind"] != "can":
            continue
        keep = {k: o.get(k) for k in ("obj", "outcome", "where", "crushed", "f_pad_max_N", "pick_rank",
                                      "ev_tilt_state", "ev_tilt_max_deg", "ev_slip_state", "ev_slip_max_mm",
                                      "m_hat", "triggered", "a_max", "release_base_m", "final_state", "failures")}
        rows.append(dict(seed=seed, order="swapped" if swapped else "s5b", swing=bool((o.get("ev_tilt_max_deg") or 0) > SWING_DEG),
                         **keep, **summarize(rec, i)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    s0, n = SEEDS
    seeds = list(range(s0, s0 + n))
    cfg = {"script": "scripts/arm_s5_swing_diag.py", "mu": MU, "seeds": [s0, n], "orders": ["s5b", "swapped"],
           "swing_deg": SWING_DEG, "onset_deg": ONSET_DEG, "pre_s": PRE_S,
           "note": "diagnosis of S5b (runs/2027-01-01_arm_s5_eval_s9700); same code and settings, nothing tuned"}
    run = create_run(f"arm_s5_swing_diag_s{s0}", cfg)
    t0 = time.perf_counter()
    res = run_pool(_task, [(sw, sd) for sw in (False, True) for sd in seeds], a.workers, log_dir=run / "pool_logs")
    rows = [r for rs in res for r in rs]
    write_rows(run, rows, "cans.csv")
    write_metrics(run, dict(wall_s=time.perf_counter() - t0, pool_reruns=POOL_RETRIES, pool_incidents=POOL_INCIDENTS,
                            n_rows=len(rows)))
    print(run)


if __name__ == "__main__":
    main()
