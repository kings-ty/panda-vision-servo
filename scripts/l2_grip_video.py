"""Video (or a live MuJoCo viewer) of L2-D2 rollouts: the expert, the BC grip, a phase handover and an
expert offset, on the same seed. An outside view, the hand camera inset, and a strip chart of the BC
command against the expert's planned grip for the same state, and of the pad force.

  python scripts/l2_grip_video.py OUT.mp4                                    # default four clips, seed 11600
  python scripts/l2_grip_video.py OUT.mp4 --clips R0@-@11600 R1@F0:2@11600 --speed 2
  mjpython scripts/l2_grip_video.py --view --clips R1@F0:2@11600             # live viewer (macOS: mjpython)

Clip = CONDITION@CHECKPOINT@SEED; CHECKPOINT may also be a policy .npz path relative to the repo. Conditions: R0 (expert), R1 (BC grip, expert trigger), R3x (BC grip
and trigger), HO:<DESCEND|CLOSE|SETTLE|LIFT_SETTLE> (expert until that phase, BC after), D:<mm> (expert
grip + offset). Rendering only reads MjData; the outcome shown is the episode's own classification.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from l2_grip import load_pol  # noqa: E402
from panda_core.learning import grip_diag as gd  # noqa: E402

W, H, FPS = 960, 600, 30
PLOT_H = 150
FONT, BIG = ImageFont.load_default(15), ImageFont.load_default(21)
DEFAULT = ["R0@-@11600", "R1@F0:2@11600", "HO:LIFT_SETTLE@F0:10@11600", "D:-4@-@11600"]
TITLE = {"R0": "expert (R0)", "R1": "BC grip + expert trigger (R1)", "R3x": "BC grip + BC trigger (R3x)"}


def parse(clip):
    cond, agent, seed = clip.rsplit("@", 2)
    kw = {}
    if cond == "R1":
        kw = dict(handover="start", trig="expert")
    elif cond == "R3x":
        kw = dict(handover="start", trig="bc")
    elif cond.startswith("HO:"):
        kw = dict(handover=cond[3:], trig="bc")
    elif cond.startswith("D:"):
        kw = dict(delta=float(cond[2:]) * 1e-3)
    elif cond != "R0":
        raise SystemExit(f"unknown condition {cond}")
    if agent.endswith(".npz"):                          # any checkpoint file (L2-F/L2-G: obs_ext.ExtPolicy)
        from panda_core.learning import bc, obs_ext
        pol = obs_ext.ExtPolicy(bc.load_npz(ROOT / agent))
    else:
        pol = None if agent == "-" else load_pol(agent)
    if (pol is None) != (cond == "R0" or cond.startswith("D:")):
        raise SystemExit(f"{clip}: BC conditions need a checkpoint (e.g. F0:2), R0 and D: need '-'")
    if cond in TITLE:
        name = TITLE[cond]
    elif cond.startswith("HO:"):
        name = f"expert until {cond[3:]}, BC after"
    else:
        name = f"expert grip {float(cond[2:]):+g} mm offset"
    if pol is not None and not agent.endswith(".npz"):
        name += f"   [{agent.replace(':', ' e')}]"
    elif pol is not None:
        name += f"   [{Path(agent).parent.name} {Path(agent).stem.replace('policy_', '')}]"
    return int(seed), pol, kw, name


def strip(hist, t_now):
    """Strip chart of the last 8 s: grip command vs expert plan (mm, 0-40) and pad force (N, 0-60)."""
    im = Image.new("RGB", (W, PLOT_H), (20, 22, 28))
    dr = ImageDraw.Draw(im)
    x0, x1, span = 60, W - 20, 8.0
    y_top, y_bot = 22, PLOT_H - 12
    for v, lab in ((0, "0"), (20, "20"), (40, "40 mm")):
        y = y_bot - (y_bot - y_top) * v / 40
        dr.line([(x0, y), (x1, y)], fill=(55, 58, 66))
        dr.text((8, y - 7), lab, font=FONT, fill=(160, 160, 160))
    yc = y_bot - (y_bot - y_top) * 20 / 60                # 20 N crush line on the force scale
    dr.line([(x0, yc), (x1, yc)], fill=(150, 60, 60))
    dr.text((x1 - 110, yc - 17), "20 N (crush)", font=FONT, fill=(200, 100, 100))

    def pts(key, vmax):
        out = []
        for t, d in hist:
            if t_now - t <= span and d[key] is not None and np.isfinite(d[key]):
                out.append((x1 - (x1 - x0) * (t_now - t) / span, y_bot - (y_bot - y_top) * min(d[key], vmax) / vmax))
        return out
    for key, vmax, col, w in (("pad", 60, (235, 120, 60), 2), ("plan", 40, (170, 170, 170), 2), ("cmd", 40, (70, 150, 255), 2)):
        p = pts(key, vmax)
        if len(p) > 1:
            dr.line(p, fill=col, width=w)
    dr.text((x0, 3), "blue: grip command sent   grey: expert's planned grip in this state   orange: pad force (0-60 N)",
            font=FONT, fill=(220, 220, 220))
    return np.asarray(im)


def put(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for txt, xy, font, colour in lines:
        dr.text(xy, txt, font=font, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def record(clip, speed, frames, view=False):
    seed, pol, kw, name = parse(clip)
    st = dict(next=None, r=None, v=None, hist=[], wall=None)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.45, -0.05, 0.22]
    cam.distance, cam.azimuth, cam.elevation = 1.35, 150, -22

    def hook(sc, ctl, i, agent):
        d = sc.data
        L = agent.cans[-1] if agent.cans else None
        k = max(L["plan"]) if L and L["plan"] else None
        plan = L["plan"][k] if k is not None else None
        bc = bool(L["bc_on"].get(k, False)) if k is not None else False
        pad = gd._pad_now(next(h for h in ctl.robot.hooks if h.__class__.__name__ == "PadForceMeter"), sc, i)
        cmd = float(d.ctrl[7])
        if view:
            if st["v"] is None:
                from mujoco import viewer as mjv
                st["v"] = mjv.launch_passive(sc.model, d)
                st["wall"] = (time.perf_counter(), d.time)
            if not st["v"].is_running():
                raise KeyboardInterrupt
            st["v"].sync()
            lag = (d.time - st["wall"][1]) / speed - (time.perf_counter() - st["wall"][0])
            if lag > 0:
                time.sleep(lag)
            return
        if st["next"] is None:
            st["next"] = d.time
        st["hist"].append((d.time, dict(cmd=cmd * 1e3, plan=None if plan is None else plan * 1e3, pad=pad)))
        if d.time + 1e-9 < st["next"]:
            return
        st["next"] += speed / FPS
        if st["r"] is None:
            st["r"] = (mujoco.Renderer(sc.model, H - PLOT_H, W), mujoco.Renderer(sc.model, 150, 200))
        out, wrist = st["r"]
        out.update_scene(d, cam)
        img = out.render().copy()
        wrist.update_scene(d, "hand_cam")
        img[8:158, W - 208:W - 8] = wrist.render()
        can = sc.cans[i]
        who = "BC" if bc else "expert"
        err = "" if plan is None else f"   BC - expert: {(cmd - plan) * 1e3:+5.1f} mm" if bc else ""
        img = put(img, [
            (name, (12, 10), BIG, (255, 255, 255)),
            (f"seed {seed}   t {d.time:5.1f} s   x{speed:g}   sim, no real robot", (12, 40), FONT, (255, 255, 255)),
            (f"can: {can.name} ({can.mass * 1e3:.0f} g)   phase: {ctl.state}   grip by: {who}", (12, 62), FONT, (255, 255, 255)),
            (f"command {cmd * 1e3:5.1f} mm   expert plan {'-' if plan is None else f'{plan * 1e3:5.1f}'} mm{err}",
             (12, 84), FONT, (120, 190, 255)),
            (f"pad force {pad:5.1f} N", (12, 106), FONT, (255, 170, 110) if pad < 20 else (255, 90, 90)),
            ("hand camera", (W - 206, 162), FONT, (255, 255, 255))])
        frames.append(np.vstack([img, strip(st["hist"], d.time)]))

    try:
        rows, _ = gd.run(seed, pol, post_hook=hook, **kw)
    except KeyboardInterrupt:
        return None
    finally:
        if st["r"]:
            for r in st["r"]:
                r.close()
        if st["v"] is not None:
            st["v"].close()
    if frames and not view:
        summary = [(f"{name}: " + ", ".join(f"{r['can']} {r['outcome_s3']} (peak {r['f_pad_max_N']:.0f} N)" for r in rows),
                    (12, H - PLOT_H - 34), BIG, (255, 230, 120))]
        frames += [put(frames[-1], summary)] * FPS * 2
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--clips", nargs="+", default=DEFAULT)
    ap.add_argument("--speed", type=float, default=3.0)
    ap.add_argument("--view", action="store_true", help="live MuJoCo viewer instead of a file (macOS: run with mjpython)")
    a = ap.parse_args()
    if not a.view and not a.out:
        ap.error("give OUT.mp4 or --view")
    frames = []
    for c in a.clips:
        rows = record(c, a.speed, frames, a.view)
        if rows:
            print(c, [(r["can"], r["outcome_s3"], round(r["f_pad_max_N"], 1)) for r in rows], flush=True)
    if a.view:
        return
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
                            "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    for f in frames:
        enc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    enc.stdin.close()
    enc.wait()
    print(a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
