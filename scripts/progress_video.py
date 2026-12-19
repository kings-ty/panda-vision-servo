"""Step-by-step video of Track A so far (A1 RGB-D/GT, A2 pose, A3 evaluation harness).

    pip install -e ".[video]"   # Pillow, for Korean text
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
        return label(p, [name, "추정 없음"]), None
    draw_points(p, obs, r.T_world_obj, vis_pts, MAGENTA)
    e = pose_errors(r.T_world_obj, T_gt, err_pts)
    if r.valid and e.grasp_ok:
        verdict, col = "valid, 잡기 기준 OK", GREEN
    elif r.valid:
        verdict, col = "valid인데 틀림 (false valid)", RED
    elif e.grasp_ok:
        verdict, col = "맞는데 거부함", YELLOW
    else:
        verdict, col = "거부함 (틀린 추정)", DIM
    cv2.rectangle(p, (0, 0), (p.shape[1] - 1, p.shape[0] - 1), col, 8)
    p = label(p, [name, f"위치 {e.trans_mm:.1f} mm, 회전 {e.rot_sym_deg:.1f}°",
                  f"신뢰도 {r.confidence:.2f} -> {verdict}"])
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
    card(v, "panda-vision-servo  ·  Track A 진행 상황 (2026-12-16 ~ 12-18)",
         "A1 → A2 → A3: 무엇을 했나", [
             "출발점: 기존 HSV visual servo는 빨간 픽셀의 중심만 따라가서, 물체 옆으로 손이 갔다.",
             "목표: 물체의 6D pose(위치+방향)를 추정해서 잡는다. Track A는 그 순서대로 간다.",
             "",
             "A1  ROS 없는 시뮬레이터 + 손목 RGB-D 카메라 + 정답(GT) pose     [완료]",
             "A2  depth와 물체 모델로 6D pose 추정 + 신뢰도                      [완료]",
             "A3  조건을 바꿔 가며 추정기를 재는 평가 harness                     [완료]",
             "A4  추정한 pose로 실제로 잡기, HSV servo와 비교                     [다음]",
             "",
             "!이 영상에서 로봇은 아직 아무것도 잡지 않는다. 팔은 기존 waypoint로 옮겨 놓기만 한다.",
             "~모든 장면은 MuJoCo 시뮬레이션이다. 실제 로봇·센서 검증은 하지 않았다.",
             "~카드의 숫자는 커밋된 runs/ 디렉터리에서 읽는다 (카드마다 경로 표시).",
         ], 9)


def chapter_a1(v, scene, ext, cam, vis_pts):
    m = json.loads((A1_RUN / "metrics.json").read_text())
    card(v, "A1 · RGB-D와 정답(GT)", "카메라가 본 것을 믿을 수 있는가", [
        "만든 것: panda_core.sim — ROS 없이 Mac에서 돈다.",
        "  손목 카메라 RGB, depth, 카메라 행렬 K, 카메라 위치, 물체의 정답 pose",
        "  perception은 Observation만 받는다. 정답 pose는 평가 쪽에서만 꺼낼 수 있다.",
        "",
        "확인한 것 (50 장면 × 팔 자세 3개 = 150 관측):",
        f"  depth로 되돌린 물체 점 → 실제 표면까지 오차: p95 {m['c1_all_p95_mm']:.4f} mm   (기준 ≤ 3 mm)",
        f"  depth가 광선 길이가 아니라 z값인지: 오차 {m['c2_z_err_median_mm']:.4f} mm, "
        f"광선 길이로 보면 {m['c2_raylength_err_median_mm']:.0f} mm",
        f"  물체 윤곽이 모델 윤곽과 맞는지: 최대 {m['c3b_silhouette_px_max_gated']:.2f} px",
        f"  관측 한 번 {m['c8_observe_ms_median']:.0f} ms",
        "",
        f"~출처: {A1_RUN}/metrics.json",
    ], 9)
    for seed in (0, 1):
        scene.reset(seed, "home")
        T_gt = scene.gt_object_pose().T_world_obj
        p3_err = ""
        for k, (leg, q) in enumerate(arm_path(28)):
            scene.set_arm(q)
            obs = scene.observe()
            seg = scene.segmentation()
            p1 = label(external(scene, ext, cam), [f"외부 시점 (seed {seed})", "perception은 안 씀"])
            p2 = obs.rgb.copy()
            draw_points(p2, obs, T_gt, vis_pts, GREEN)
            p2 = label(p2, ["손목 RGB", "초록 = 정답 pose의 모델 점"])
            p3 = depth_colour(obs.depth)
            cs, _ = cv2.findContours(seg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(p3, cs, -1, (255, 255, 255), 2)
            lines = ["손목 depth (가까울수록 빨강)"]
            if seg.sum() >= 200 and k % 4 == 0:
                err = checks.backprojection_errors(scene, obs, seg, max_points=400) * 1000
                p3_err = f"되돌린 점 오차 median {np.median(err):.4f} mm"
            lines.append(p3_err if seg.sum() >= 200 else "물체 픽셀 부족")
            p3 = label(p3, lines)
            v.add(footage(f"A1 · 팔 {leg}", [p1, p2, p3], [
                "카메라 모델 확인: 초록 점(정답 pose에 놓은 물체 모델)이 화면 속 물체와 겹치면 K와 카메라 위치가 맞다.",
                "depth의 물체 픽셀을 3D로 되돌려 물체 표면까지 재면 0에 가깝다 (흰 선 = 물체 영역).",
                "이것은 '측정 도구가 맞다'는 확인이다. 아직 추정은 없다.",
            ]))


def a2_table(v):
    keys = json.loads((A2_RUNS["retry 2 (seeds 3000-3099)"] / "metrics.json").read_text())["gate"]["plane_prior"]
    crit = []
    for k in keys:
        m = re.fullmatch(r"c\d+_(.+)_(le|ge)_(\d+)(mm|deg|pct|ms)", k)
        if m:
            unit = {"pct": "%", "deg": "°"}.get(m[4], " " + m[4])
            crit.append(f"{m[1]} {'≤' if m[2] == 'le' else '≥'} {m[3]}{unit}")
    lines = ["판정 기준 (home + pre_grasp, 새 seed 200회; run의 gate 항목에서 읽음):",
             "  " + ", ".join(crit),
             f"  grasp = xy ≤ {GRASP_XY * 1e3:.0f} mm, yaw ≤ {GRASP_YAW:.0f}°, z ≤ {GRASP_Z * 1e3:.0f} mm, "
             f"기울기 ≤ {GRASP_TILT:.0f}°  (pose_metrics.py)",
             ""]
    lines.append(f"{'시도':<28}{'위치':>9}{'회전':>8}{'ADD-S':>9}{'잡기':>8}{'false valid':>13}   판정")
    for name, run in A2_RUNS.items():
        mj = json.loads((run / "metrics.json").read_text())
        g = mj["summary"]["plane_prior"]["gate"]
        ok = mj["gate"]["plane_prior"]["all"]
        lines.append(f"{name:<28}{g['trans_mm_median_valid']:>7.1f}mm{g['rot_sym_deg_median_valid']:>7.2f}°"
                     f"{100 * g['adds_success_rate']:>8.1f}%{100 * g['grasp_success_rate']:>7.1f}%"
                     f"{100 * g['false_valid_rate']:>11.1f}%    {'통과' if ok else '실패'}")
    lines += ["",
              "첫 시도: 물체가 놓이는 기울기를 '가장 넓은 면'으로 잡았는데 실제로는 2.3° 틀렸다 (A2.md 재시도 1).",
              "재시도 1: 무게중심이 올라가는 안정면으로 바꿈(0.14°) + 빈 공간 검사. 정확도는 해결, 거부가 과함.",
              "재시도 2: 윤곽 검사 점을 4000→12000, 임계값 규칙을 '맞는 추정을 거부하지 않게' 수정 → 통과.",
              "!매 판정은 한 번도 안 쓴 새 seed로 했다 (튜닝 1000-1099와 분리).",
              "~출처: " + ", ".join(str(r) for r in A2_RUNS.values())]
    card(v, "A2 · 결과", "세 번 판정, 세 번째에 통과", lines, 13)


def chapter_a2(v, scene, ext, cam, vis_pts, err_pts):
    card(v, "A2 · 모델 기반 6D pose 추정", "depth + 물체 모델 → 물체의 위치와 방향", [
        "방법 (plane_prior):",
        "  1. depth에서 테이블 평면을 찾는다 (RANSAC).",
        "  2. 빨간 물체 픽셀을 3D 점으로 만든다.",
        "  3. 물체는 테이블 위에 놓여 있다 → 높이와 기울기는 정해져 있고, yaw만 찾으면 된다.",
        "     점들의 긴 축 방향으로 yaw 후보 2개를 만든다.",
        "  4. 각 후보를 ICP로 맞춘다 (x, y, z, yaw 4자유도).",
        "  5. 신뢰도 = 점 적합도 × 윤곽 일치 × (1 - 테이블 아래 비율) × (1 - 빈 공간에 놓인 비율)",
        "     신뢰도가 임계값보다 낮으면 valid = False (모르면 모른다고 한다).",
        "",
        "다음 영상: 같은 장면에서 첫 시도와 최종 버전 비교. 초록 = 정답, 보라 = 추정.",
        "~테두리 색: 초록 valid+맞음 / 빨강 valid인데 틀림 / 노랑 맞는데 거부 / 회색 거부(틀림)",
    ], 10)
    ref_first = load_reference(FIRST_ATTEMPT.reference, rest=FIRST_ATTEMPT.rest)
    ref_final = load_reference(PoseConfig().reference, rest=PoseConfig().rest)
    est = {"첫 시도": PoseEstimator(FIRST_ATTEMPT, ref_first),
           "최종 (재시도 2)": PoseEstimator(PoseConfig(), ref_final)}
    rows = list(csv.DictReader(open(A2_RUNS["retry 2 (seeds 3000-3099)"] / "raw.csv")))
    for seed, why in ((3001, "보통 장면"),
                      (3003, "첫 시도가 '틀렸는데 valid'였던 장면"),
                      (3005, "첫 시도가 '맞는데 거부'했던 장면")):
        assert any(r["seed"] == str(seed) for r in rows)
        scene.reset(seed, "home")
        T_gt = scene.gt_object_pose().T_world_obj
        for leg, q in arm_path(24):
            scene.set_arm(q)
            obs = scene.observe()
            panels = [label(external(scene, ext, cam), [f"외부 시점 (seed {seed})", why])]
            for name, e in est.items():
                panels.append(pose_panel(obs, T_gt, e.estimate(obs), vis_pts, err_pts, name)[0])
            v.add(footage(f"A2 · 팔 {leg}", panels, [
                "매 프레임 그 프레임의 RGB-D만으로 새로 추정한다 (이전 프레임 정보 없음).",
                "seed 3003·3005는 첫 시도의 실패가 보이도록 고른 판정용 seed다. 전체 수치는 결과 카드에.",
                "lower(아주 가까움)에서는 물체가 화면을 벗어나 최종 버전도 거부한다 — 알려진 한계.",
            ]))
    a2_table(v)
    card(v, "A2 · 사후 수정 (A3에서 발견)", "같은 입력에 다른 답이 나오던 버그", [
        "증상: depth에 노이즈가 있으면 같은 장면을 두 번 추정해도 결과가 달랐다 (10 장면 중 9).",
        "원인: Open3D의 테이블 평면 RANSAC이 멀티스레드라 실행마다 달라짐.",
        "  A2의 재현성 테스트는 노이즈 없는 depth만 써서 못 잡았다.",
        "수정: 평면 RANSAC만 단일 스레드로 (+8 ms). 노이즈 depth 재현성 테스트 추가 (수정 전 실패, 후 통과).",
        "확인: A2 판정 seed 3000-3099를 다시 돌려 지연 시간 외 지표 동일 → A2 통과 유지.",
        "",
        "~출처: runs/2026-12-18_a2_pose_eval_s3000, tests/test_pose_determinism.py",
    ], 8)
    card(v, "A1/A2/A3 · 사후 수정 2 (영상 만들다 발견)", "첫 RGB 렌더만 다르던 버그", [
        "증상: 영상에서 다시 그린 장면의 판정이 run 기록과 달랐다.",
        "확인: 물리 상태, depth, segmentation은 같고, 새 SimScene의 첫 RGB 렌더만 바닥 음영이 다르다.",
        "  대부분 첫 프레임의 그림자 처리다 (그림자 끄면 168,726 → 178 px). 나머지 178 px 원인은 모른다.",
        "영향: 모든 run에서 첫 관측 하나. A1 기준 4 테스트는 실행 순서 덕분에 통과하고 있었다.",
        "수정: SimScene 생성 시 렌더 한 번 버림 + 이력 독립성 테스트 (수정 전 실패, 후 통과).",
        "재확인: A1 150행 동일, A2 튜닝 임계값 0.29 그대로, A2 판정 통과 유지, A3 재실행 (다음 카드).",
        "",
        "~출처: docs/track-a/A1.md, A2.md, A3.md의 사후 수정 절",
    ], 9)


def a3_chart(v):
    s = json.loads((A3_RUN / "metrics.json").read_text())["summary"]["perception"]
    img = np.full((H, W, 3), BG, np.uint8)
    names = {"position": "물체 위치", "depth_noise": "depth 노이즈", "occlusion": "가림",
             "distance": "카메라 거리"}
    items = [(60, 24, "A3 · 결과 (A2 추정기, 조건마다 100 seed, 4000-4099)", 24, BLUE),
             (60, 58, "막대: 초록 = 잡기 기준 성공률 (선 90%),  빨강 = 틀렸는데 valid 비율 (×10 확대, 선 2%)",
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
    items.append((60, 690, f"출처: {A3_RUN}/metrics.json   (숫자: 잡기 성공 / false valid)", 18, DIM))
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
    card(v, "A3 · 평가 harness", "조건을 하나씩 나쁘게 만들며 어디서 무너지는지 잰다", [
        "기준 조건: pre_grasp 시점, 물체 ±3 cm, 노이즈 없음, 가림 없음. 축마다 하나씩만 바꾼다.",
        "  물체 위치: ±3 cm → 중심에서 3-6 cm → 6-9 cm",
        "  depth 노이즈: 0, 1, 2, 4 mm (+ 픽셀 5% 결손)",
        "  가림: 물체 앞에 회색 판, 물체의 0 / 10 / 25 / 40%",
        "  카메라 거리: 0.45 m (home) → 0.20 m (lower)",
        "",
        "harness 자체 검증 (9개 기준 모두 통과):",
        f"  정답 pose를 넣으면 잡기 {100 * gt:.0f}%, 정답+알려진 노이즈는 {100 * gn:.0f}% "
        f"(이론값 {100 * m['gt_noise_expected_grasp']:.1f}%) → 채점기가 맞다",
        f"  같은 설정 두 번 실행: {repeat_rows}행 중 지연 시간 외 값이 다른 행 {repeat_diff}",
        "",
        f"~출처: {A3_RUN}",
    ], 10)
    rows = list(csv.DictReader(open(A3_RUN / "raw.csv")))
    fv = [r for r in rows if r["source"] == "perception" and r["axis"] == "occlusion"
          and r["level"] == "25%" and r["valid"] == "True" and r["grasp_ok"] == "False"]
    seed = int(fv[0]["seed"])
    rec = {(r["axis"], r["level"]): r for r in rows
           if r["source"] == "perception" and r["seed"] == str(seed)}
    mismatches = []
    est = PoseEstimator(PoseConfig(), load_reference(PoseConfig().reference, rest=PoseConfig().rest))
    names = {"position": "물체 위치", "depth_noise": "depth 노이즈", "occlusion": "가림",
             "distance": "카메라 거리"}
    for axis, levels in harness.AXES.items():
        cache = {}
        for level in levels:
            obs, T_gt, info = harness._observe(scene, seed, level, cache)
            r = est.estimate(obs)
            p1, e = pose_panel(obs, T_gt, r, vis_pts, err_pts, f"{names[axis]}: {level.label}")
            o = rec[(axis, level.label)]
            if (str(r.valid), str(bool(e and e.grasp_ok))) != (o["valid"], o["grasp_ok"]):
                mismatches.append((axis, level.label))
            p2 = label(depth_colour(obs.depth), ["추정기가 받은 depth",
                                                 f"카메라-물체 {info['cam_obj_dist_m']:.2f} m"])
            g = s["perception"][axis][level.label]
            p3 = np.full((480, 640, 3), BG, np.uint8)
            p3 = label(p3, ["100 seed 집계", f"{names[axis]} = {level.label}",
                            f"잡기 기준 성공 {100 * g['grasp_success_rate']:.0f}%",
                            f"틀렸는데 valid {100 * g['false_valid_rate']:.0f}%",
                            f"valid 비율 {100 * g['valid_rate']:.0f}%",
                            f"위치 오차 median {g['trans_mm_median_valid'] or float('nan'):.1f} mm"],
                       size=40)
            frame = footage(f"A3 · {names[axis]} 축 (seed {seed})", [p1, p2, p3], [
                "왼쪽: 이 seed 한 장면의 추정 (초록 정답, 보라 추정). 오른쪽: 같은 조건 100 seed 집계.",
                f"seed {seed}는 25% 가림에서 '틀렸는데 valid'가 나온 {len(fv)}개 seed 중 첫 번째라서 골랐다.",
                "모든 장면이 이렇게 틀리지는 않는다 — 비율은 오른쪽 숫자. 이 장면의 판정은 run 기록과 같다.",
            ])
            v.add(frame, int(1.6 * FPS))
        scene.cfg.object_r_range = None
    if mismatches:
        raise SystemExit(f"A3 frames disagree with {A3_RUN}: {mismatches}")
    a3_chart(v)
    bd = json.loads((A3_RUN / "metrics.json").read_text())["breakdown"]["perception"]
    nice = lambda x: {"tuning box +-3cm": "±3 cm", "ring 3-6cm": "3-6 cm", "ring 6-9cm": "6-9 cm",
                      "home-pre_grasp": "0.38 m", "pre_grasp": "0.32 m",
                      "pre_grasp-lower": "0.26 m", "lower": "0.20 m"}.get(x, x or "없음")
    slides = [float(r["trans_mm"]) for r in rows if r["source"] == "perception"
              and r["axis"] == "occlusion" and r["level"] in ("25%", "40%")
              and r["valid"] == "True" and r["grasp_ok"] == "False"]
    card(v, "A3 · 해석", "정확도보다 신뢰도가 먼저 무너진다", [
        "잡기 < 90% 시작  /  false valid > 2% 시작",
        *[f"  {names[a]}:  {nice(b['grasp_below'])}  /  {nice(b['false_valid_above'])}" for a, b in bd.items()],
        "",
        "모든 축에서 '틀린 추정을 valid라고 하는 것'이 '정확도가 떨어지는 것'보다 먼저 온다.",
        "  신뢰도 임계값 0.29는 깨끗한 장면에서 정했고, 조건이 바뀌면 지켜지지 않는다.",
        f"틀린 valid는 전부 물체 긴 축 방향 미끄러짐 (A3.md). 가림 25-40%의 틀린 valid {len(slides)}개 중",
        f"  {sum(x > 20 for x in slides)}개가 20 mm를 넘는다 (최대 {max(slides):.0f} mm).",
        "!→ 깨끗한 시뮬 depth에서의 A2 통과는 실제 센서에 그대로 옮겨지지 않는다.",
        "~노이즈는 가우시안이지 실제 센서 모델이 아니다. 출처: " + str(A3_RUN),
    ], 12)


def outro(v):
    card(v, "다음 · A4", "추정한 pose로 실제로 잡기 (아직 시작 안 함, 기준 초안부터)", [
        "필요한 것: IK (기존 코드에는 없음 — Phase 0에서 확인), 물체 frame 기준 grasp pose.",
        "A3에서 나온 설계 방향 (결정 아님, A4 기준 초안에서 승인받을 것):",
        "  pre_grasp(0.32 m)에서 다시 추정한다. 더 가까이 가면 물체가 화면을 벗어난다.",
        "  valid만 믿지 않는다: 그리퍼 폭·들어 올린 높이로 실패를 감지하고 한 번 재시도.",
        "  같은 seed로 기존 HSV servo와 성공률을 비교한다.",
        "",
        "PR: #4 (A2), #5 (A3) 리뷰 대기. #1-#3도 대기 중.",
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
