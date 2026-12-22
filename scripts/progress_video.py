"""Step-by-step video of Track A so far (A1 RGB-D/GT, A2 pose, A3 evaluation harness).

    pip install -e ".[video]"   # Pillow, for text rendering
    PYTHONPATH=. python scripts/progress_video.py --out progress.mp4

Footage is rendered live from panda_core; every number on a title card is read from a committed
runs/ directory, which the card names. Nothing here grasps: the arm is placed joint-wise along the
existing waypoints (home -> pre_grasp -> lower). Grasping is A4.
"""
import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from panda_core import checks
from panda_core.eval import harness
from panda_core.eval.pose_metrics import GRASP_TILT, GRASP_XY, GRASP_YAW, GRASP_Z, pose_errors
from panda_core.perception.model import load_reference
from panda_core.perception.pose import PoseConfig, PoseEstimator
from panda_core.sim import ARM_POSES, SimScene

W, H, FPS = 1280, 720, 12
PW, PH = 416, 312
BG, FG, DIM = (18, 20, 26), (235, 235, 235), (150, 155, 165)
GREEN, MAGENTA, RED, YELLOW, BLUE = (60, 220, 60), (255, 60, 255), (255, 80, 80), (255, 220, 0), (90, 160, 255)
FONT_PATHS = ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/Library/Fonts/Arial Unicode.ttf"]
RUNS = Path("runs")
A1_RUN = RUNS / "2026-12-19_a1_backprojection"
A2_RUNS = {"first attempt (seeds 0-99)": RUNS / "2026-12-16_a2_pose_eval",
           "retry 1 (seeds 2000-2099)": RUNS / "2026-12-17_a2_pose_eval_s2000",
           "retry 2 (seeds 3000-3099)": RUNS / "2026-12-19_a2_pose_eval_s3000"}
A3_RUN = RUNS / "2026-12-19_a3_eval_s4000"
A3_REPEAT = RUNS / "2026-12-19_a3_eval_s4000_2"

FIRST_ATTEMPT = PoseConfig(rest="largest", free_space=False, check_points=4000, min_confidence=0.26)


def font(size):
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


class Video:
    def __init__(self, out):
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "23", out], stdin=subprocess.PIPE)
        self.n = 0

    def add(self, frame, repeat=1):
        b = np.ascontiguousarray(frame, np.uint8).tobytes()
        for _ in range(repeat):
            self.p.stdin.write(b)
            self.n += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def draw_text(img, items):
    """items: (x, y, text, size, color). Draws with a dark outline so it reads on footage."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for x, y, s, size, color in items:
        d.text((x, y), s, font=font(size), fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im).copy()


def card(video, chapter, title, lines, secs):
    img = np.full((H, W, 3), BG, np.uint8)
    items = [(60, 40, chapter, 24, BLUE), (60, 76, title, 40, FG)]
    y = 150
    for s in lines:
        size, color = 24, FG
        if s.startswith("~"):
            s, color, size = s[1:], DIM, 20
        if s.startswith("!"):
            s, color = s[1:], YELLOW
        items.append((60, y, s, size, color))
        y += size + 14
    video.add(draw_text(img, items), int(secs * FPS))


def footage(chapter, panels, captions):
    """Up to three panels (RGB arrays) in a row, with a chapter bar and caption lines below."""
    img = np.full((H, W, 3), BG, np.uint8)
    x = (W - len(panels) * PW - (len(panels) - 1) * 16) // 2
    for p in panels:
        img[70:70 + PH, x:x + PW] = cv2.resize(p, (PW, PH), interpolation=cv2.INTER_AREA)
        x += PW + 16
    items = [(24, 18, chapter, 26, BLUE)]
    for i, s in enumerate(captions):
        items.append((40, 400 + i * 34, s, 22, FG if i else YELLOW))
    return draw_text(img, items)


def label(p, lines, color=FG, size=30):
    return draw_text(p, [(10, 8 + i * (size + 6), s, size, color) for i, s in enumerate(lines)])


def draw_points(img, obs, T, pts, color):
    (u, v), z = checks.project(obs, pts @ T[:3, :3].T + T[:3, 3])
    ok = (z > 0) & (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
    for a, b in zip(u[ok].astype(int), v[ok].astype(int)):
        cv2.circle(img, (a, b), 2, color, -1)


def depth_colour(depth, far=0.6):
    d = np.clip(np.nan_to_num(depth) / far, 0, 1)
    c = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO)
    c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
    c[~(depth > 0)] = 0
    return c


def pose_panel(obs, T_gt, r, vis_pts, err_pts, name):
    p = obs.rgb.copy()
    draw_points(p, obs, T_gt, vis_pts, GREEN)
    if np.allclose(r.T_world_obj, np.eye(4)):
        return label(p, [name, "no estimate"]), None
    draw_points(p, obs, r.T_world_obj, vis_pts, MAGENTA)
    e = pose_errors(r.T_world_obj, T_gt, err_pts)
    if r.valid and e.grasp_ok:
        verdict, col = "valid, grasp criterion OK", GREEN
    elif r.valid:
        verdict, col = "valid but wrong (false valid)", RED
    elif e.grasp_ok:
        verdict, col = "right but rejected", YELLOW
    else:
        verdict, col = "rejected (wrong estimate)", DIM
    cv2.rectangle(p, (0, 0), (p.shape[1] - 1, p.shape[0] - 1), col, 8)
    p = label(p, [name, f"position {e.trans_mm:.1f} mm, rotation {e.rot_sym_deg:.1f}°",
                  f"confidence {r.confidence:.2f} -> {verdict}"])
    return p, e


def arm_path(frames_per_leg):
    for a, b in (("home", "pre_grasp"), ("pre_grasp", "lower")):
        qa, qb = np.array(ARM_POSES[a]), np.array(ARM_POSES[b])
        for k in range(frames_per_leg):
            s = (1 - np.cos(np.pi * k / (frames_per_leg - 1))) / 2
            yield f"{a} -> {b}", qa + s * (qb - qa)


def external(scene, renderer, cam):
    renderer.update_scene(scene.data, camera=cam)
    return renderer.render().copy()


# ---------------------------------------------------------------------------------------- chapters

def intro(v):
    card(v, "panda-vision-servo  ·  Track A progress (2026-12-16 to 12-18)",
         "A1 → A2 → A3: what was done", [
             "Starting point: the existing HSV visual servo followed only the centre of red pixels, so the hand went beside the object.",
             "Goal: estimate the object's 6D pose (position + orientation) and grasp it. Track A goes in that order.",
             "",
             "A1  ROS-free simulator + wrist RGB-D camera + ground-truth (GT) pose     [done]",
             "A2  6D pose estimate from depth and the object model + confidence     [done]",
             "A3  evaluation harness that measures the estimator under changing conditions     [done]",
             "A4  grasp with the estimated pose, compare with the HSV servo     [next]",
             "",
             "!The robot does not grasp anything in this video. The arm is only moved along the existing waypoints.",
             "~Every scene is a MuJoCo simulation. Nothing was validated on a real robot or sensor.",
             "~Card numbers are read from committed runs/ directories (each card shows its path).",
         ], 9)


def chapter_a1(v, scene, ext, cam, vis_pts):
    m = json.loads((A1_RUN / "metrics.json").read_text())
    card(v, "A1 · RGB-D and ground truth (GT)", "Can we trust what the camera sees?", [
        "Built: panda_core.sim — runs on a Mac without ROS.",
        "  wrist camera RGB, depth, camera matrix K, camera pose, the object's GT pose",
        "  Perception receives only an Observation. The GT pose is available only to evaluation.",
        "",
        "Checked (50 scenes × 3 arm poses = 150 observations):",
        f"  object points back-projected from depth → distance to the true surface: p95 {m['c1_all_p95_mm']:.4f} mm   (criterion ≤ 3 mm)",
        f"  depth is z, not ray length: error {m['c2_z_err_median_mm']:.4f} mm, "
        f"read as ray length {m['c2_raylength_err_median_mm']:.0f} mm",
        f"  object outline matches the model outline: max {m['c3b_silhouette_px_max_gated']:.2f} px",
        f"  one observation {m['c8_observe_ms_median']:.0f} ms",
        "",
        f"~source: {A1_RUN}/metrics.json",
    ], 9)
    for seed in (0, 1):
        scene.reset(seed, "home")
        T_gt = scene.gt_object_pose().T_world_obj
        p3_err = ""
        for k, (leg, q) in enumerate(arm_path(28)):
            scene.set_arm(q)
            obs = scene.observe()
            seg = scene.segmentation()
            p1 = label(external(scene, ext, cam), [f"outside view (seed {seed})", "not used by perception"])
            p2 = obs.rgb.copy()
            draw_points(p2, obs, T_gt, vis_pts, GREEN)
            p2 = label(p2, ["wrist RGB", "green = model points at the GT pose"])
            p3 = depth_colour(obs.depth)
            cs, _ = cv2.findContours(seg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(p3, cs, -1, (255, 255, 255), 2)
            lines = ["wrist depth (closer = redder)"]
            if seg.sum() >= 200 and k % 4 == 0:
                err = checks.backprojection_errors(scene, obs, seg, max_points=400) * 1000
                p3_err = f"back-projected point error median {np.median(err):.4f} mm"
            lines.append(p3_err if seg.sum() >= 200 else "too few object pixels")
            p3 = label(p3, lines)
            v.add(footage(f"A1 · arm {leg}", [p1, p2, p3], [
                "Camera model check: if the green points (the object model at the GT pose) overlap the object on screen, K and the camera pose are right.",
                "Back-projecting the object's depth pixels to 3D and measuring to the object surface gives nearly 0 (white line = object region).",
                "This checks that the measuring tool is right. There is no estimation yet.",
            ]))


def a2_table(v):
    keys = json.loads((A2_RUNS["retry 2 (seeds 3000-3099)"] / "metrics.json").read_text())["gate"]["plane_prior"]
    crit = []
    for k in keys:
        m = re.fullmatch(r"c\d+_(.+)_(le|ge)_(\d+)(mm|deg|pct|ms)", k)
        if m:
            unit = {"pct": "%", "deg": "°"}.get(m[4], " " + m[4])
            crit.append(f"{m[1]} {'≤' if m[2] == 'le' else '≥'} {m[3]}{unit}")
    lines = ["Judgement criteria (home + pre_grasp, 200 new-seed trials; read from the run's gate entries):",
             "  " + ", ".join(crit),
             f"  grasp = xy ≤ {GRASP_XY * 1e3:.0f} mm, yaw ≤ {GRASP_YAW:.0f}°, z ≤ {GRASP_Z * 1e3:.0f} mm, "
             f"tilt ≤ {GRASP_TILT:.0f}°  (pose_metrics.py)",
             ""]
    lines.append(f"{'attempt':<28}{'position':>9}{'rotation':>8}{'ADD-S':>9}{'grasp':>8}{'false valid':>13}   verdict")
    for name, run in A2_RUNS.items():
        mj = json.loads((run / "metrics.json").read_text())
        g = mj["summary"]["plane_prior"]["gate"]
        ok = mj["gate"]["plane_prior"]["all"]
        lines.append(f"{name:<28}{g['trans_mm_median_valid']:>7.1f}mm{g['rot_sym_deg_median_valid']:>7.2f}°"
                     f"{100 * g['adds_success_rate']:>8.1f}%{100 * g['grasp_success_rate']:>7.1f}%"
                     f"{100 * g['false_valid_rate']:>11.1f}%    {'pass' if ok else 'fail'}")
    lines += ["",
              "First attempt: the object's resting tilt came from the 'largest face', which was 2.3° off (A2.md retry 1).",
              "Retry 1: switched to the stable face under the centre of mass (0.14°) + free-space check. Accuracy fixed, too many rejections.",
              "Retry 2: outline check points 4000→12000, threshold rule changed to 'never reject a correct estimate' → pass.",
              "!Each judgement used new seeds never used before (separate from tuning seeds 1000-1099).",
              "~source: " + ", ".join(str(r) for r in A2_RUNS.values())]
    card(v, "A2 · results", "Three judgements, passed on the third", lines, 13)


def chapter_a2(v, scene, ext, cam, vis_pts, err_pts):
    card(v, "A2 · model-based 6D pose estimation", "depth + object model → the object's position and orientation", [
        "Method (plane_prior):",
        "  1. Find the table plane in depth (RANSAC).",
        "  2. Turn red object pixels into 3D points.",
        "  3. The object rests on the table → height and tilt are fixed; only yaw is unknown.",
        "     Two yaw candidates come from the points' long axis.",
        "  4. Fit each candidate with ICP (4 DOF: x, y, z, yaw).",
        "  5. confidence = point fit × outline match × (1 - fraction below the table) × (1 - fraction in free space)",
        "     If confidence is below the threshold, valid = False (it says when it does not know).",
        "",
        "Next clip: first attempt vs final version on the same scenes. Green = GT, magenta = estimate.",
        "~Border colour: green valid+right / red valid but wrong / yellow right but rejected / grey rejected (wrong)",
    ], 10)
    ref_first = load_reference(FIRST_ATTEMPT.reference, rest=FIRST_ATTEMPT.rest)
    ref_final = load_reference(PoseConfig().reference, rest=PoseConfig().rest)
    est = {"first attempt": PoseEstimator(FIRST_ATTEMPT, ref_first),
           "final (retry 2)": PoseEstimator(PoseConfig(), ref_final)}
    rows = list(csv.DictReader(open(A2_RUNS["retry 2 (seeds 3000-3099)"] / "raw.csv")))
    for seed, why in ((3001, "ordinary scene"),
                      (3003, "scene where the first attempt was 'wrong but valid'"),
                      (3005, "scene where the first attempt 'rejected a right estimate'")):
        assert any(r["seed"] == str(seed) for r in rows)
        scene.reset(seed, "home")
        T_gt = scene.gt_object_pose().T_world_obj
        for leg, q in arm_path(24):
            scene.set_arm(q)
            obs = scene.observe()
            panels = [label(external(scene, ext, cam), [f"outside view (seed {seed})", why])]
            for name, e in est.items():
                panels.append(pose_panel(obs, T_gt, e.estimate(obs), vis_pts, err_pts, name)[0])
            v.add(footage(f"A2 · arm {leg}", panels, [
                "Each frame is estimated afresh from that frame's RGB-D only (no information from earlier frames).",
                "Seeds 3003 and 3005 are judgement seeds chosen to show the first attempt's failures. Totals are on the results card.",
                "At lower (very close) the object leaves the image and the final version rejects too — a known limit.",
            ]))
    a2_table(v)
    card(v, "A2 · post-hoc fix (found in A3)", "A bug that gave different answers for the same input", [
        "Symptom: with noisy depth, estimating the same scene twice gave different results (9 of 10 scenes).",
        "Cause: Open3D's table-plane RANSAC is multi-threaded, so it differs between runs.",
        "  A2's reproducibility test used only noise-free depth, so it missed this.",
        "Fix: plane RANSAC only runs single-threaded (+8 ms). Added a noisy-depth reproducibility test (fails before, passes after).",
        "Check: reran A2 judgement seeds 3000-3099; all metrics but latency identical → A2 still passes.",
        "",
        "~source: runs/2026-12-18_a2_pose_eval_s3000, tests/test_pose_determinism.py",
    ], 8)
    card(v, "A1/A2/A3 · post-hoc fix 2 (found while making the video)", "A bug where only the first RGB render differed", [
        "Symptom: the verdict of a scene re-rendered for the video differed from the run record.",
        "Check: physics state, depth and segmentation are equal; only the first RGB render of a new SimScene has different floor shading.",
        "  Mostly first-frame shadow handling (shadows off: 168,726 → 178 px). The cause of the other 178 px is unknown.",
        "Impact: one first observation in every run. The A1 criterion 4 test was passing only thanks to run order.",
        "Fix: discard one render when creating a SimScene + a history-independence test (fails before, passes after).",
        "Rechecked: A1 150 rows identical, A2 tuned threshold still 0.29, A2 judgement still passes, A3 rerun (next card).",
        "",
        "~source: post-hoc fix sections of docs/track-a/A1.md, A2.md, A3.md",
    ], 9)


def a3_chart(v):
    s = json.loads((A3_RUN / "metrics.json").read_text())["summary"]["perception"]
    img = np.full((H, W, 3), BG, np.uint8)
    names = {"position": "object position", "depth_noise": "depth noise", "occlusion": "occlusion",
             "distance": "camera distance"}
    items = [(60, 24, "A3 · results (A2 estimator, 100 seeds per condition, 4000-4099)", 24, BLUE),
             (60, 58, "bars: green = grasp-criterion success rate (line 90%),  red = wrong-but-valid rate (×10, line 2%)",
              20, FG)]
    boxes = [(60, 110), (660, 110), (60, 410), (660, 410)]
    for (bx, by), (axis, levels) in zip(boxes, s.items()):
        cw, ch = 560, 240
        items.append((bx, by - 4, names[axis], 22, YELLOW))
        top, base = by + 34, by + 34 + 150
        cv2.line(img, (bx, base), (bx + cw, base), DIM, 1)
        y90 = base - int(0.9 * 150)
        cv2.line(img, (bx, y90), (bx + cw, y90), GREEN, 1)
        y2 = base - int(0.02 * 10 * 150)
        cv2.line(img, (bx, y2), (bx + cw, y2), RED, 1)
        slot = cw // len(levels)
        for i, (lab, g) in enumerate(levels.items()):
            x = bx + i * slot + 6
            bw = max(8, (slot - 16) // 2)
            gh = int(g["grasp_success_rate"] * 150)
            fh = int(min(1.0, g["false_valid_rate"] * 10) * 150)
            cv2.rectangle(img, (x, base - gh), (x + bw, base), GREEN, -1)
            cv2.rectangle(img, (x + bw + 2, base - fh), (x + 2 * bw + 2, base), RED, -1)
            short = lab.replace("tuning box +-3cm", "±3cm").replace("+5%drop", "+5%")
            short = short.replace("home-pre_grasp", "0.38m").replace("pre_grasp-lower", "0.26m")
            short = short.replace("pre_grasp", "0.32m").replace("home", "0.45m").replace("lower", "0.20m")
            items.append((x, base + 6, short, 15, FG))
            items.append((x, base + 26, f"{100 * g['grasp_success_rate']:.0f}/{100 * g['false_valid_rate']:.0f}%",
                          15, DIM))
        _ = top, ch
    items.append((60, 690, f"source: {A3_RUN}/metrics.json   (numbers: grasp success / false valid)", 18, DIM))
    v.add(draw_text(img, items), 12 * FPS)


def chapter_a3(v, scene, vis_pts, err_pts):
    m = json.loads((A3_RUN / "metrics.json").read_text())
    s = m["summary"]
    gt = s["gt"]["position"]["tuning box +-3cm"]["grasp_success_rate"]
    gn = s["gt_noise"]["position"]["tuning box +-3cm"]["grasp_success_rate"]
    ra = list(csv.DictReader(open(A3_RUN / "raw.csv")))
    rb = list(csv.DictReader(open(A3_REPEAT / "raw.csv")))
    assert len(ra) == len(rb)
    repeat_rows = len(ra)
    repeat_diff = sum(any(x[c] != y[c] for c in x if not c.startswith("ms")) for x, y in zip(ra, rb))
    card(v, "A3 · evaluation harness", "Make one condition worse at a time and measure where it breaks", [
        "Baseline: pre_grasp viewpoint, object ±3 cm, no noise, no occlusion. One axis changes at a time.",
        "  object position: ±3 cm → 3-6 cm from centre → 6-9 cm",
        "  depth noise: 0, 1, 2, 4 mm (+ 5% of pixels dropped)",
        "  occlusion: a grey plate in front of the object, 0 / 10 / 25 / 40% of the object",
        "  camera distance: 0.45 m (home) → 0.20 m (lower)",
        "",
        "Harness self-check (all 9 criteria pass):",
        f"  GT pose in: grasp {100 * gt:.0f}%, GT + known noise {100 * gn:.0f}% "
        f"(theory {100 * m['gt_noise_expected_grasp']:.1f}%) → the scorer is right",
        f"  same settings run twice: {repeat_diff} of {repeat_rows} rows differ apart from latency",
        "",
        f"~source: {A3_RUN}",
    ], 10)
    rows = list(csv.DictReader(open(A3_RUN / "raw.csv")))
    fv = [r for r in rows if r["source"] == "perception" and r["axis"] == "occlusion"
          and r["level"] == "25%" and r["valid"] == "True" and r["grasp_ok"] == "False"]
    seed = int(fv[0]["seed"])
    rec = {(r["axis"], r["level"]): r for r in rows
           if r["source"] == "perception" and r["seed"] == str(seed)}
    mismatches = []
    est = PoseEstimator(PoseConfig(), load_reference(PoseConfig().reference, rest=PoseConfig().rest))
    names = {"position": "object position", "depth_noise": "depth noise", "occlusion": "occlusion",
             "distance": "camera distance"}
    for axis, levels in harness.AXES.items():
        cache = {}
        for level in levels:
            obs, T_gt, info = harness._observe(scene, seed, level, cache)
            r = est.estimate(obs)
            p1, e = pose_panel(obs, T_gt, r, vis_pts, err_pts, f"{names[axis]}: {level.label}")
            o = rec[(axis, level.label)]
            if (str(r.valid), str(bool(e and e.grasp_ok))) != (o["valid"], o["grasp_ok"]):
                mismatches.append((axis, level.label))
            p2 = label(depth_colour(obs.depth), ["depth given to the estimator",
                                                 f"camera-object {info['cam_obj_dist_m']:.2f} m"])
            g = s["perception"][axis][level.label]
            p3 = np.full((480, 640, 3), BG, np.uint8)
            p3 = label(p3, ["100-seed totals", f"{names[axis]} = {level.label}",
                            f"grasp-criterion success {100 * g['grasp_success_rate']:.0f}%",
                            f"wrong but valid {100 * g['false_valid_rate']:.0f}%",
                            f"valid rate {100 * g['valid_rate']:.0f}%",
                            f"position error median {g['trans_mm_median_valid'] or float('nan'):.1f} mm"],
                       size=40)
            frame = footage(f"A3 · {names[axis]} axis (seed {seed})", [p1, p2, p3], [
                "Left: the estimate for this one seed (green GT, magenta estimate). Right: 100-seed totals for the same condition.",
                f"Seed {seed} was chosen as the first of the {len(fv)} seeds that were 'wrong but valid' at 25% occlusion.",
                "Not every scene is this wrong — the rate is the number on the right. This scene's verdict matches the run record.",
            ])
            v.add(frame, int(1.6 * FPS))
        scene.cfg.object_r_range = None
    if mismatches:
        raise SystemExit(f"A3 frames disagree with {A3_RUN}: {mismatches}")
    a3_chart(v)
    bd = json.loads((A3_RUN / "metrics.json").read_text())["breakdown"]["perception"]
    nice = lambda x: {"tuning box +-3cm": "±3 cm", "ring 3-6cm": "3-6 cm", "ring 6-9cm": "6-9 cm",
                      "home-pre_grasp": "0.38 m", "pre_grasp": "0.32 m",
                      "pre_grasp-lower": "0.26 m", "lower": "0.20 m"}.get(x, x or "none")
    slides = [float(r["trans_mm"]) for r in rows if r["source"] == "perception"
              and r["axis"] == "occlusion" and r["level"] in ("25%", "40%")
              and r["valid"] == "True" and r["grasp_ok"] == "False"]
    card(v, "A3 · interpretation", "Confidence breaks before accuracy does", [
        "grasp < 90% starts  /  false valid > 2% starts",
        *[f"  {names[a]}:  {nice(b['grasp_below'])}  /  {nice(b['false_valid_above'])}" for a, b in bd.items()],
        "",
        "On every axis, 'calling a wrong estimate valid' comes before 'accuracy dropping'.",
        "  The 0.29 confidence threshold was set on clean scenes and does not hold when conditions change.",
        f"Every wrong valid is a slide along the object's long axis (A3.md). Of the {len(slides)} wrong valids at 25-40% occlusion,",
        f"  {sum(x > 20 for x in slides)} exceed 20 mm (max {max(slides):.0f} mm).",
        "!→ A2 passing on clean simulated depth does not carry over to a real sensor as is.",
        "~The noise is Gaussian, not a real sensor model. Source: " + str(A3_RUN),
    ], 12)


def outro(v):
    card(v, "Next · A4", "Grasp with the estimated pose (not started; criteria draft first)", [
        "Needed: IK (none in the existing code — checked in Phase 0), a grasp pose in the object frame.",
        "Design direction from A3 (not decided; to be approved in the A4 criteria draft):",
        "  Re-estimate at pre_grasp (0.32 m). Any closer and the object leaves the image.",
        "  Do not trust valid alone: detect failure from gripper width and lifted height, and retry once.",
        "  Compare success rates with the existing HSV servo on the same seeds.",
        "",
        "PRs: #4 (A2), #5 (A3) awaiting review. #1-#3 also waiting.",
    ], 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="progress.mp4")
    ap.add_argument("--only", nargs="*", default=None, help="subset of intro a1 a2 a3 outro")
    args = ap.parse_args()
    want = set(args.only or ["intro", "a1", "a2", "a3", "outro"])

    scene = SimScene()
    ext = mujoco.Renderer(scene.model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.6, 0.0, 0.2]
    cam.distance, cam.azimuth, cam.elevation = 1.4, 135, -25
    vis_pts = load_reference("full", 800).points
    err_pts = load_reference("full", 2000).points
    v = Video(args.out)
    try:
        if "intro" in want:
            intro(v)
        if "a1" in want:
            chapter_a1(v, scene, ext, cam, vis_pts)
        if "a2" in want:
            chapter_a2(v, scene, ext, cam, vis_pts, err_pts)
        if "a3" in want:
            chapter_a3(v, scene, vis_pts, err_pts)
        if "outro" in want:
            outro(v)
    finally:
        v.close()
        ext.close()
        scene.close()
    print(args.out, v.n, "frames", f"{v.n / FPS:.0f} s")


if __name__ == "__main__":
    main()
