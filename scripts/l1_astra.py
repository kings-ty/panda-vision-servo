"""L1 (docs/track-c/L1.md): gpt-6.3-astra as an event-driven grip-force policy on the crush-limit
sort task, at finger-can mu 0.2 (the condition no fixed force solves; development sweep in L1.md).

    python scripts/l1_astra.py baselines                       # other strategies on seeds 9600-9699 (free)
    python scripts/l1_astra.py fake [--obs tactile] [--n 5] [--start 9000]   # scripted fake LLM (free)
    python scripts/l1_astra.py live --pilot                    # seed 9600 only: PAID API calls
    python scripts/l1_astra.py live --obs full --n 40          # PAID (cached answers are free)
    python scripts/l1_astra.py repeat RUN --k 5                # same observation k times: PAID, consistency
    python scripts/l1_astra.py replay RUN [--moving] [--video OUT.mp4]   # cache only: free

Paid calls stop once runs/l1_astra_ledger.json reaches COST_CAP_USD. Episodes run one at a time.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_mass_eval import wilson  # noqa: E402

from panda_core.eval import crush, llm_policy as lp  # noqa: E402
from panda_core.runs import create_run, write_metrics, write_rows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "runs" / "l1_astra_cache.jsonl"
LEDGER = ROOT / "runs" / "l1_astra_ledger.json"
MU = 0.2
MUS = [MU]
BASE_SEEDS = list(range(9600, 9700))
BASELINES = ["early_max_tare", "weigh", "weigh_max_escalate", "fixed_20", "fixed_gentle", "fixed_max", "slip_step", "admit"]
F_CRUSH = crush.F_CRUSH_CRITERION
MAX_T_PER_CAN = 240.0          # s simulated: room for the latency holds
CURRENT = {}                   # the active LLMGrip, for the video overlay


def make_attach(client, obs="full", moving=False):
    def attach(robot, ctl, can, task, kp, rec):
        system = lp.system_prompt(task.f_crush, kp * can.radius, task.f_gentle, crush.TORQUE_SIGMA,
                                  crush.TACTILE3_SIGMA, obs)
        lift = crush.LiftLoad(rec, mode="torque", tare_state="TARE")
        g = lp.LLMGrip(client, system, rec, can, kp, crush.TARE_HOLD_S, lift, task.f_gentle, obs, moving)
        g.attach(ctl)
        CURRENT["grip"], CURRENT["can"] = g, can.name
    return attach


class ActionReplay:
    """Moving counterfactual: the answer the reference run got for (seed, can, attempt), whatever the
    observation now is (the timeline changes, so the observation does; L1.md)."""

    def __init__(self, run_dir, zero_latency=False):
        self.ans, self.zero = {}, zero_latency
        for line in (Path(run_dir) / "decisions.jsonl").read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                for d in e["decisions"]:
                    self.ans[(e["seed"], e["can"], d["attempt"] + 1)] = dict(text=d.get("text"), latency_s=d["latency_s"],
                                                                            status=d.get("status"), cost_usd=0.0)
        self.missing = 0

    def ask(self, system, user, nonce=None):
        a = self.ans.get((CURRENT["seed"], CURRENT["can"], json.loads(user)["attempt"]))
        if a is None:                 # e.g. a retry the reference run never made: counted, force kept
            self.missing += 1
            return dict(text=None, latency_s=0.0, status="no_reference_answer", cost_usd=0.0)
        return dict(a, cached=True, latency_s=0.0 if self.zero else a["latency_s"])


_SCENE = None


def episode(seed, mu, strategy, frame_hook=None):
    global _SCENE
    from panda_core.sim.sort_scene import SortScene
    if _SCENE is None:
        _SCENE = SortScene()
    s = _SCENE
    s.set_can_friction(mu)
    CURRENT["seed"] = seed
    t0 = time.perf_counter()
    try:
        r = crush.run_crush_episode(s, seed, strategy, crush.CrushTask(F_CRUSH), mu, crush.EVAL_CLEARANCE,
                                    crush.EVAL_AVOID, frame_hook=frame_hook, max_t_per_can=MAX_T_PER_CAN)
    finally:
        s.set_can_friction(1.0)
    rows = []
    for c in r["cans"]:
        row = dict(strategy=strategy, f_crush=F_CRUSH, mu=mu, seed=seed, sim_unstable=r["sim_unstable"],
                   wall_s=round(time.perf_counter() - t0, 2), **c)
        rows.append(row)
    return rows


def _pool_task(a):
    strategy, mu, seed = a
    crush.GENTLE_FRAC = 1.0 if strategy == "fixed_20" else 0.75     # fixed_20: fixed_gentle at 20 N
    try:
        rows = episode(seed, mu, "fixed_gentle" if strategy == "fixed_20" else strategy)
    finally:
        crush.GENTLE_FRAC = 0.75
    for r in rows:
        r["strategy"] = strategy
    return rows


def summarise(rows, strategies):
    out = {}
    for st in strategies:
        rs = [r for r in rows if r["strategy"] == st]
        if not rs:
            continue
        e = [r for r in rs if r["can"] == "can_empty"]
        f = [r for r in rs if r["can"] == "can_full"]
        es, ec = sum(r["outcome_s3"] == "sorted" for r in e), sum(bool(r["crushed"]) for r in e)
        fs = sum(r["outcome_s3"] == "sorted" for r in f)
        ff = sum(r["outcome_s3"] == "sorted" and int(r["attempts"]) == 1 for r in f)
        v = dict(n_empty=len(e), n_full=len(f), empty_sorted=es, empty_crushed=ec, full_sorted=fs, full_first=ff,
                 empty_sorted_ci=wilson(es, len(e)), full_sorted_ci=wilson(fs, len(f)), full_first_ci=wilson(ff, len(f)),
                 score=sum(r["score_s3"] for r in rs),
                 by_mu={str(mu): dict(empty=sum(r["outcome_s3"] == "sorted" for r in e if r["mu"] == mu),
                                      full=sum(r["outcome_s3"] == "sorted" for r in f if r["mu"] == mu)) for mu in MUS},
                 outcomes={k: sum(r["outcome_s3"] == k for r in rs) for k in ("sorted", "crushed", "floor", "not_moved", "wrong_bin")},
                 sim_time_per_can_s=float(np.median([float(r["time_s"]) for r in rs])))
        if st == "llm":
            lat = [x for r in rs for x in (json.loads(r["llm_latency_s"]) if isinstance(r.get("llm_latency_s"), str)
                                           else r.get("llm_latency_s") or [])]
            v.update(calls=sum(int(r.get("llm_calls") or 0) for r in rs), invalid=sum(int(r.get("llm_invalid") or 0) for r in rs),
                     latency_median_s=float(np.median(lat)) if lat else None, latency_max_s=max(lat) if lat else None,
                     cost_usd=sum(float(r.get("llm_cost_usd") or 0) for r in rs))
        out[st] = v
    return out


def _strip(rows):
    """Rows for the CSV; the decision logs go to decisions.jsonl."""
    dec = []
    for r in rows:
        d = r.pop("llm_decisions", None)
        if d is not None:
            dec.append(dict(seed=r["seed"], mu=r["mu"], can=r["can"], decisions=d))
            r["llm_latency_s"] = json.dumps(r.get("llm_latency_s"))
    return rows, dec


def run_llm(client, episodes, name, extra_cfg, obs="full", moving=False):
    crush.LLM_ATTACH = make_attach(client, obs, moving)
    run_dir = create_run(name, dict(script=f"scripts/l1_astra.py {name}", episodes=episodes, f_crush=F_CRUSH,
                                    model=lp.MODEL, effort=lp.EFFORT, max_output_tokens=lp.MAX_OUTPUT_TOKENS,
                                    prices_usd_per_M=[lp.PRICE_IN, lp.PRICE_CACHED, lp.PRICE_OUT], cost_cap_usd=lp.COST_CAP_USD,
                                    ramp_s=lp.RAMP_S, lift_pause_m=lp.LIFT_PAUSE_M, max_t_per_can=MAX_T_PER_CAN,
                                    clearance=crush.EVAL_CLEARANCE, avoid=crush.EVAL_AVOID, obs=obs, moving=moving,
                                    f_close=crush.GENTLE_FRAC * F_CRUSH, **extra_cfg))
    rows, stopped = [], None
    t0 = time.perf_counter()
    for seed, mu in episodes:
        try:
            rs = episode(seed, mu, "llm")
        except (lp.BudgetStop, lp.ApiError, lp.CacheMiss) as e:
            stopped = f"{type(e).__name__} at seed {seed} mu {mu}: {e}"
            print("STOP", stopped)
            break
        rows += rs
        print(seed, mu, [(r["can"], r["outcome_s3"], r["attempts"], round(r["f_pad_max_N"], 1), r.get("llm_calls")) for r in rs])
    rows, dec = _strip(rows)
    (run_dir / "decisions.jsonl").write_text("".join(json.dumps(d) + "\n" for d in dec))
    write_metrics(run_dir, dict(summary=summarise(rows, ["llm"]), stopped=stopped, episodes_done=len(rows) // 2,
                                ledger=lp.Ledger(LEDGER).d, wall_s=time.perf_counter() - t0))
    write_rows(run_dir, rows)
    print(run_dir)
    return run_dir, rows


def fake_policy(o):
    """A scripted stand-in (tests and the free dry run): gentle close; full grip if the load looks heavy."""
    if o.get("previous_attempts"):
        f = 46.0
    elif "load_kg" in o:
        f = 46.0 if (o["load_kg"] or 0) > 0.18 else o["current_force_N"]
    else:                          # tactile: summed upward pad force (-z) above the gentle preload's share
        f = 46.0 if o["pads_N"] and -(o["pads_N"][0][2] + o["pads_N"][1][2]) > 2.0 else o["current_force_N"]
    return json.dumps({"force_N": f, "reason": "fake"})


def video(run_dir, out, client, obs="full", speed=2.0):
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    import csv
    with open(Path(run_dir) / "raw.csv") as f:
        rows = list(csv.DictReader(f))
    episodes = sorted({(int(r["seed"]), float(r["mu"])) for r in rows})
    crush.LLM_ATTACH = make_attach(client, obs)
    W, H, FPS = 960, 540, 30
    FONT, BIG = ImageFont.load_default(15), ImageFont.load_default(21)
    frames = []
    from panda_core.sim.sort_scene import SortScene
    global _SCENE
    if _SCENE is None:
        _SCENE = SortScene()
    outside = mujoco.Renderer(_SCENE.model, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.42, -0.05, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.75, 155, -24
    for seed, mu in episodes:
        st = dict(next=None)

        def hook(sc, ctl, i):
            d = sc.data
            if st["next"] is None:
                st["next"] = d.time
            if d.time + 1e-9 < st["next"]:
                return
            st["next"] += speed / FPS
            outside.update_scene(d, cam)
            im = Image.fromarray(outside.render().copy())
            dr = ImageDraw.Draw(im)
            g = CURRENT.get("grip")
            lines = [(f"L1: gpt-6.3-astra sets the grip from touch{' and torque' if obs == 'full' else ''} (no VLA)", (12, 10), BIG, (255, 255, 255)),
                     (f"seed {seed}   finger-can mu {mu:g}   t {d.time:5.1f} s   x{speed:g}   crush limit {F_CRUSH:g} N (empty can)", (12, 38), FONT, (255, 255, 255)),
                     (f"state: {ctl.state if ctl is not None else '-'}" + (f"   can {i + 1} of 2" if i is not None else ""), (12, 60), FONT, (255, 255, 255))]
            if g is not None and ctl is not None:
                lines.append((f"commanded squeeze: {g.f_cmd:.1f} N", (12, 82), FONT, (255, 230, 120)))
                if g.decisions:
                    k = g.decisions[-1]
                    waiting = d.time < k["t"] + k["latency_s"]
                    head = f"asked 1 cm into the lift (attempt {k['attempt'] + 1}): " + (f"Astra thinking... {k['latency_s']:.1f} s, robot holds still" if waiting
                                                                              else f"force {k['force_N'] if k['force_N'] is not None else 'invalid'} N")
                    lines.append((head, (12, H - 66), FONT, (120, 220, 255)))
                    if not waiting:
                        lines.append((f"\"{k['reason'][:110]}\"", (12, H - 44), FONT, (255, 255, 255)))
                    o = k["obs"]
                    lines.append((f"it saw: load {o.get('load_kg', 'not given')} kg, pad normal " + (f"{abs(o['pads_N'][0][1]) + abs(o['pads_N'][1][1]):.1f} N" if o['pads_N'] else "none yet"), (12, H - 22), FONT, (200, 200, 200)))
            for txt, xy, font, col in lines:
                dr.text(xy, txt, font=font, fill=col, stroke_width=2, stroke_fill=(0, 0, 0))
            frames.append(np.asarray(im))

        CURRENT.clear()
        rs = episode(seed, mu, "llm", frame_hook=hook)
        last = frames[-1]
        im = Image.fromarray(last.copy())
        dr = ImageDraw.Draw(im)
        for k, r in enumerate(rs):
            dr.text((12, 110 + 24 * k), f"{r['can']}: {r['outcome_s3']}, attempts {r['attempts']}, peak pad force {r['f_pad_max_N']:.1f} N",
                    font=BIG, fill=(255, 230, 120), stroke_width=2, stroke_fill=(0, 0, 0))
        frames += [np.asarray(im)] * FPS * 2
    outside.close()
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
                            "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for f in frames:
        enc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    enc.stdin.close()
    enc.wait()
    print(out, len(frames), "frames")


def repeat(run_dir, k):
    """The first D2 observation of each can type in RUN, asked k more times (separate cache entries)."""
    import csv
    cfg = json.loads(json.dumps(__import__("yaml").safe_load((Path(run_dir) / "config.yaml").read_text())))
    obs = cfg.get("obs", "full")
    dec = [json.loads(l) for l in (Path(run_dir) / "decisions.jsonl").read_text().splitlines() if l.strip()]
    client = lp.CachedClient(CACHE, LEDGER, live=True)
    from panda_core.sim.sort_scene import SortScene
    sc = SortScene()
    can = sc.cans[0]
    task = crush.CrushTask(F_CRUSH)
    from panda_core.eval.sort import STRONG
    system = lp.system_prompt(task.f_crush, STRONG.kp * can.radius, task.f_gentle, crush.TORQUE_SIGMA,
                              crush.TACTILE3_SIGMA, obs)
    sc.close()
    out = {}
    for typ in ("can_empty", "can_full"):
        d = next((e for e in dec if e["can"] == typ and e["decisions"]), None)
        if d is None:
            continue
        first = d["decisions"][0]
        forces = [first["force_N"]]
        for j in range(k):
            try:
                a = client.ask(system, lp.obs_text(first["obs"]), nonce=f"repeat{j}")
            except (lp.BudgetStop, lp.ApiError) as e:
                print("STOP", e)
                break
            forces.append(lp.parse_force(a["text"], STRONG.kp * can.radius)[0])
        out[typ] = dict(seed=d["seed"], obs=first["obs"], forces=forces)
        print(typ, forces)
    run = create_run("l1_astra_repeat", dict(script="scripts/l1_astra.py repeat", of=str(run_dir), k=k, obs=obs))
    write_metrics(run, dict(repeat=out, ledger=lp.Ledger(LEDGER).d))
    print(run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baselines", "fake", "live", "repeat", "replay"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--obs", choices=["full", "tactile"], default="full")
    ap.add_argument("--n", type=int, default=None, help="episodes (seeds from --start)")
    ap.add_argument("--start", type=int, default=9600)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--moving", action="store_true", help="replay only: the arm does not pause (counterfactual)")
    ap.add_argument("--zero-latency", action="store_true", help="replay only: answers applied at once (counterfactual)")
    ap.add_argument("--video", default=None)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    n = 1 if a.pilot else (a.n or 5)
    episodes = [(s, MU) for s in range(a.start, a.start + n)]
    tag = f"{a.obs}_s{a.start}_n{n}"
    if a.cmd == "baselines":
        from panda_core.pool import run_pool
        run_dir = create_run("l1_baselines_mu0.2_s9600", dict(script="scripts/l1_astra.py baselines", strategies=BASELINES,
                                                             seeds=BASE_SEEDS, mus=MUS, f_crush=F_CRUSH))
        rows = [r for ep in run_pool(_pool_task, [(st, MU, s) for st in BASELINES for s in BASE_SEEDS], a.workers,
                                     log_dir=run_dir / "pool_logs") for r in ep]
        summ = summarise(rows, BASELINES)
        write_metrics(run_dir, dict(summary=summ))
        write_rows(run_dir, rows)
        print(run_dir)
        for k_, v in summ.items():
            print(f"{k_:20s} empty {v['empty_sorted']}/{v['n_empty']} crushed {v['empty_crushed']} | full {v['full_sorted']}/{v['n_full']} first {v['full_first']}")
    elif a.cmd == "fake":
        fake = lp.FakeClient(fake_policy, latency_s=2.0)
        run_dir, _ = run_llm(fake, episodes, f"l1_fake_{tag}", dict(client="fake, latency 2.0 s"), a.obs)
        if a.video:
            video(run_dir, a.video, fake, a.obs)
    elif a.cmd == "live":
        client = lp.CachedClient(CACHE, LEDGER, live=True)
        run_llm(client, episodes, "l1_astra_pilot" if a.pilot else f"l1_astra_{tag}", dict(client="live, cached"), a.obs)
    elif a.cmd == "repeat":
        repeat(a.run, a.k)
    elif a.cmd == "replay":
        import csv
        import yaml
        cfg = yaml.safe_load((Path(a.run) / "config.yaml").read_text())
        obs = cfg.get("obs", "full")
        with open(Path(a.run) / "raw.csv") as f:
            ref = list(csv.DictReader(f))
        eps = sorted({(int(r["seed"]), float(r["mu"])) for r in ref})
        cf = a.moving or a.zero_latency
        client = ActionReplay(a.run, a.zero_latency) if cf else lp.CachedClient(CACHE, LEDGER, live=False)
        _, rows = run_llm(client, eps, "l1_astra_replay" + ("_moving" if a.moving else "") + ("_zero" if a.zero_latency else ""),
                          dict(client="cache only", replay_of=a.run), obs, a.moving)
        if cf:
            print("counterfactual (the reference run's answers, arm does not pause): missing answers",
                  client.missing, [(r["seed"], r["can"], r["outcome_s3"]) for r in rows])
            return
        key = lambda r: (int(r["seed"]), float(r["mu"]), r["can"])
        got = {key(r): (r["outcome_s3"], int(r["attempts"]), round(float(r["f_pad_max_N"]), 6)) for r in rows}
        want = {key(r): (r["outcome_s3"], int(r["attempts"]), round(float(r["f_pad_max_N"]), 6)) for r in ref}
        same = got == want
        print("replay identical:", same)
        if not same:
            print({k_: (want.get(k_), got.get(k_)) for k_ in set(want) | set(got) if want.get(k_) != got.get(k_)})
        if a.video and same:
            video(a.run, a.video, client, obs)


if __name__ == "__main__":
    main()
