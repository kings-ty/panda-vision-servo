"""Demo video of what panda_core does so far (A1 RGB-D/GT, A2 pose, work in progress).

    python scripts/demo_video.py --out demo.mp4 [--seeds 1000 1003]

Panels: external view | wrist RGB with HSV mask and depth inset |
plane_prior pose vs GT | fpfh pose vs GT. The arm moves home -> pre_grasp -> lower; every frame
is a fresh estimate from that frame's Observation. Green = GT silhouette points, magenta = estimate.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import mujoco
import numpy as np

from panda_core import checks
from panda_core.eval.pose_metrics import pose_errors
from panda_core.perception.hsv import red_mask
from panda_core.perception.model import load_reference
from panda_core.perception.pose import PoseConfig, PoseEstimator
from panda_core.sim import ARM_POSES, SimScene

PW, PH = 480, 360
GREEN, MAGENTA, WHITE, RED = (60, 220, 60), (255, 60, 255), (255, 255, 255), (255, 80, 80)


def text(img, lines, y0=22, color=WHITE, scale=0.5):
    for i, s in enumerate(lines):
        y = y0 + i * 20
        cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_points(img, obs, T, pts, color):
    (u, v), z = checks.project(obs, pts @ T[:3, :3].T + T[:3, 3])
    ok = (z > 0) & (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
    for x, y in zip(u[ok].astype(int), v[ok].astype(int)):
        cv2.circle(img, (x, y), 1, color, -1)


def external_view(scene, renderer, cam):
    renderer.update_scene(scene.data, camera=cam)
    return renderer.render()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1000, 1003, 1005])
    ap.add_argument("--frames-per-leg", type=int, default=40)
    args = ap.parse_args()

    scene = SimScene()
    ext = mujoco.Renderer(scene.model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.45, 0.0, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.6, 135, -25
    ref = load_reference("decimated")
    vis_pts = load_reference("full", 1500).points
    err_pts = load_reference("full", 2000).points
    est = {m: PoseEstimator(PoseConfig(init=m), ref) for m in ("plane_prior", "fpfh")}
    legs = [("home", "pre_grasp"), ("pre_grasp", "lower")]

    tmp = Path(tempfile.mkdtemp())
    n = 0
    for seed in args.seeds:
        scene.reset(seed, "home")
        T_gt = scene.gt_object_pose().T_world_obj
        for a, b in legs:
            qa, qb = np.array(ARM_POSES[a]), np.array(ARM_POSES[b])
            for k in range(args.frames_per_leg):
                s = (1 - np.cos(np.pi * k / (args.frames_per_leg - 1))) / 2
                scene.set_arm(qa + s * (qb - qa))
                obs = scene.observe()

                p1 = external_view(scene, ext, cam).copy()
                text(p1, [f"seed {seed}   arm {a} -> {b}", "external view (not used by perception)"])

                p2 = obs.rgb.copy()
                mask = red_mask(obs.rgb, roi_only=False)
                cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(p2, cs, -1, (255, 255, 0), 2)
                d = obs.depth
                dn = np.clip((d - 0.0) / 0.6, 0, 1)
                dc = cv2.applyColorMap((255 * (1 - dn)).astype(np.uint8), cv2.COLORMAP_TURBO)
                inset = cv2.resize(cv2.cvtColor(dc, cv2.COLOR_BGR2RGB), (213, 160))
                p2[-160:, -213:] = inset
                text(p2, ["A1: wrist camera RGB + HSV mask (yellow)",
                          f"depth inset 0-0.6 m, object px {int(mask.sum())}"])

                panels = [p1, p2]
                for m, e in est.items():
                    p = obs.rgb.copy()
                    r = e.estimate(obs)
                    draw_points(p, obs, T_gt, vis_pts, GREEN)
                    lines = [f"A2 (WIP): {m}"]
                    if np.allclose(r.T_world_obj, np.eye(4)):
                        lines.append("no estimate (too few points)")
                    else:
                        draw_points(p, obs, r.T_world_obj, vis_pts, MAGENTA)
                        er = pose_errors(r.T_world_obj, T_gt, err_pts)
                        dbg = e.last_debug
                        lines += [f"trans {er.trans_mm:.1f} mm  rot(sym) {er.rot_sym_deg:.1f} deg",
                                  f"ADD-S {er.adds_mm:.1f} mm  grasp {'OK' if er.grasp_ok else 'FAIL'}",
                                  f"{dbg['ms_total']:.0f} ms  conf {r.confidence:.2f} "
                                  f"valid {r.valid}"]
                        color = GREEN if er.grasp_ok else RED
                    text(p, lines, color=WHITE)
                    if len(lines) > 1 and not np.allclose(r.T_world_obj, np.eye(4)):
                        cv2.rectangle(p, (0, 0), (p.shape[1] - 1, p.shape[0] - 1), color, 4)
                    panels.append(p)

                small = [cv2.resize(x, (PW, PH)) for x in panels]
                frame = np.vstack([np.hstack(small[:2]), np.hstack(small[2:])])
                cv2.imwrite(str(tmp / f"{n:05d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                n += 1
            print(f"seed {seed} {a}->{b} done", flush=True)
    ext.close()
    scene.close()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i",
                    str(tmp / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                    args.out], check=True)
    print(args.out, n, "frames")


if __name__ == "__main__":
    main()
