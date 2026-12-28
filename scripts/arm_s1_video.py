"""Video of ARM-style step 1 episodes (docs/arm/S1.md): an outside view, the hand camera inset,
state, the can being sorted and the running score.

  python scripts/arm_s1_video.py OUT.mp4 [--seeds 9000] [--speed 2]

Rendering only reads MjData. The outcome printed at the end is the episode's own classification.
"""
import argparse
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont  # already installed with open3d; no new dependency

from panda_core.eval.sort import SCORE, classify, run_episode
from panda_core.sim.sort_scene import SortScene

W, H, FPS = 960, 540, 30
FONT, BIG = ImageFont.load_default(16), ImageFont.load_default(22)


def put(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for txt, xy, font, colour in lines:
        dr.text(xy, txt, font=font, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def record(seed, speed, frames):
    scene = SortScene()
    outside = mujoco.Renderer(scene.model, H, W)
    wrist = mujoco.Renderer(scene.model, 150, 200)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.42, -0.05, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.75, 155, -24
    st = dict(next=None)
    names = [c.name for c in scene.cans]

    def hook(sc, ctl, i):
        d = sc.data
        if st["next"] is None:
            st["next"] = d.time
        if d.time + 1e-9 < st["next"]:
            return
        st["next"] += speed / FPS
        outside.update_scene(d, cam)
        img = outside.render().copy()
        wrist.update_scene(d, "hand_cam")
        img[8:158, W - 208:W - 8] = wrist.render()
        # live: only cans already in a bin (a can in the hand would read as "floor")
        score = sum(SCORE[o] for o in (classify(sc, j) for j in range(len(names))) if o in ("sorted", "wrong_bin"))
        what = f"{names[i]} ({sc.cans[i].mass * 1e3:.0f} g) -> green bin" if i is not None else "settle"
        frames.append(put(img, [
            ("ARM Challenge-style self benchmark, step 1 (pose_gt)", (12, 10), BIG, (255, 255, 255)),
            (f"seed {seed}   t {d.time:5.1f} s   x{speed:g}", (12, 40), FONT, (255, 255, 255)),
            (f"now: {what}", (12, 62), FONT, (255, 255, 255)),
            (f"state: {ctl.state if ctl is not None else '-'}", (12, 84), FONT, (255, 255, 255)),
            (f"score (cans in bins): {score:+d}", (12, 106), FONT, (255, 230, 120)),
            ("hand camera", (W - 206, 162), FONT, (255, 255, 255))]))

    r = run_episode(scene, seed, frame_hook=hook)
    last = frames[-1]
    summary = [(f"seed {seed}: score {r['score']:+d}, sorted {r['n_sorted']}/{len(r['cans'])}", (12, H - 80), BIG, (255, 230, 120))]
    for k, c in enumerate(r["cans"]):
        summary.append((f"{c['can']}: {c['outcome']}, tilt {c['tilt_deg']:.0f} deg, slot error {c['slot_err_mm']:.0f} mm",
                        (12, H - 50 + 20 * k - 0), FONT, (255, 255, 255)))
    frames += [put(last, summary)] * FPS * 2
    scene.close()
    outside.close()
    wrist.close()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[9000])
    ap.add_argument("--speed", type=float, default=2.0)
    a = ap.parse_args()
    frames = []
    for sd in a.seeds:
        r = record(sd, a.speed, frames)
        print(sd, r["score"], [(c["can"], c["outcome"]) for c in r["cans"]])
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "26", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    for f in frames:
        enc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    enc.stdin.close()
    enc.wait()
    print(a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
