"""Record A4 demo clips from judge-run seeds: an outside view, the hand camera inset, state and forces.

  PYTHONPATH=. python scripts/a4_demo_video.py OUT.mp4 [--speed 1.5]

Clips (seed 6000 is the first judge seed, not picked for its outcome; 6001 is the first pose failure):
  1. pose + perception, seed 6000
  2. HSV servo (replay), seed 6000
  3. pose + perception, seed 6001 (placed 59 mm off, beyond the 50 mm tolerance)
Rendering only reads MjData; each clip's result is checked against the judge run's raw.csv.
"""
import argparse
import csv
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont  # already installed with open3d; no new dependency

import panda_core.eval.a4 as A
from panda_core.grasp import GraspConfig
from panda_core.perception.model import load_reference
from panda_core.perception.pose import PoseConfig, PoseEstimator
from panda_core.sim import SimScene

RAW = Path("runs/2026-12-20_a4_ext_eval_s6000/raw.csv")
CLIPS = [(6000, "pose_perception", "6D pose (A2 estimate) + IK + contact-stop place"),
         (6000, "hsv_servo", "Baseline: original HSV visual servo (replay)"),
         (6001, "pose_perception", "Failure case: 6D pose, placed outside 50 mm tolerance")]
W, H, FPS = 640, 360, 30           # MuJoCo's default offscreen buffer is 640x480; the model is not changed
FONT, BIG = ImageFont.load_default(13), ImageFont.load_default(17)


def put(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for txt, xy, font, colour in lines:
        dr.text(xy, txt, font=font, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def judged(seed, method):
    for r in csv.DictReader(RAW.open()):
        if r["axis"] == "baseline" and int(r["seed"]) == seed and r["method"] == method:
            return r


def record(scene, seed, method, title, est, speed, sink):
    m, d = scene.model, scene.data
    outside = mujoco.Renderer(m, H, W)
    wrist = mujoco.Renderer(m, 120, 160)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.6, -0.12, 0.12]
    cam.distance, cam.azimuth, cam.elevation = 1.25, 140, -18
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    orig = A.Monitor.__call__
    st = dict(next=None)

    def hook(self, mm, dd):
        orig(self, mm, dd)
        if st["next"] is None:
            st["next"] = dd.time
        if dd.time + 1e-9 < st["next"]:
            return
        st["next"] += speed / FPS
        outside.update_scene(dd, cam, opt)
        img = outside.render().copy()
        wrist.update_scene(dd, "hand_cam")
        img[8:128, W - 168:W - 8] = wrist.render()
        table = 0.0
        for i, c in enumerate(dd.contact[:dd.ncon]):
            if self.floor in (c.geom1, c.geom2) and ({c.geom1, c.geom2} & self.box_geoms):
                mujoco.mj_contactForce(mm, dd, i, self.f6)
                table += abs(self.f6[0])
        sink.append(put(img, [(title, (10, 8), BIG, (255, 255, 255)),
                              (f"seed {seed}   t {dd.time:4.1f} s   x{speed:g}", (10, 32), FONT, (255, 255, 255)),
                              (f"state {self.state_of()}", (10, 50), FONT, (255, 255, 255)),
                              (f"table force {table:4.1f} N", (10, 68), FONT, (255, 255, 255)),
                              ("hand camera", (W - 166, 130), FONT, (255, 255, 255))]))

    A.Monitor.__call__ = hook
    try:
        r = A.run_one(scene, seed, method, est, GraspConfig())
    finally:
        A.Monitor.__call__ = orig
    ref = judged(seed, method)
    same = (str(r["pnp_success"]) == ref["pnp_success"] and r["final_state"] == ref["final_state"]
            and abs(float(r["place_err_mm"]) - float(ref["place_err_mm"])) < 1e-6)
    verdict = "pick-and-place OK" if r["pnp_success"] else "pick-and-place FAIL"
    last = put(sink[-1], [(f"result: {verdict}   place error {r['place_err_mm']:.0f} mm", (10, H - 30), BIG,
                           (80, 255, 80) if r["pnp_success"] else (255, 90, 90))])
    sink.extend([last] * FPS * 2)
    print(f"{seed} {method}: {verdict}, place err {r['place_err_mm']:.1f} mm, final {r['final_state']}, "
          f"same as judge run: {same}", flush=True)
    return same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=1.5)
    a = ap.parse_args()
    scene = SimScene()
    c = PoseConfig()
    est = PoseEstimator(c, load_reference(c.reference, rest=c.rest))
    frames, ok = [], True
    for seed, method, title in CLIPS:
        ok &= record(scene, seed, method, title, est if method == "pose_perception" else None,
                     a.speed, frames)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "28", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    for f in frames:
        enc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    print("wrote", a.out, "frames", len(frames), "all clips match judge run:", ok)


if __name__ == "__main__":
    main()
