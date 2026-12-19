"""A1 criterion 6: the wrapper gives exactly what detect_red gives."""
import cv2
import numpy as np
import pytest

from panda_core.perception import hsv
from panda_vision_servo.detection import ROI, detect_red


def images():
    out = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        img = np.full((480, 640, 3), 90, np.uint8)
        x, y = rng.integers(200, 380), rng.integers(80, 380)
        img[y:y + 40, x:x + 50] = (230, 20, 20)
        out.append(img)
    out.append(np.full((480, 640, 3), 90, np.uint8))                       # nothing
    out.append(np.random.default_rng(9).integers(0, 255, (480, 640, 3), np.uint8))  # noise
    return out


@pytest.fixture(scope="module")
def frames(scene):
    rendered = []
    for seed, pose in [(0, "home"), (1, "pre_grasp"), (2, "lower"), (3, "home")]:
        scene.reset(seed, pose)
        rendered.append(scene.observe().rgb)
    return images() + rendered


def test_ten_frames(frames):
    assert len(frames) == 10


def test_same_detection(frames):
    for rgb in frames:
        det, mask = hsv.detect(rgb)
        assert det == detect_red(rgb)


def test_mask_reproduces_detection(frames):
    """Detection recomputed from red_mask equals detect_red: the mask is the one it used."""
    for rgb in frames:
        mask = hsv.red_mask(rgb)
        h, w = rgb.shape[:2]
        y0, y1, x0, x1 = int(h * ROI[0]), int(h * ROI[1]), int(w * ROI[2]), int(w * ROI[3])
        assert not mask[:y0].any() and not mask[y1:].any()
        cs, _ = cv2.findContours(mask[y0:y1, x0:x1].astype(np.uint8) * 255,
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        det = detect_red(rgb)
        if det is None:
            assert not cs or cv2.contourArea(max(cs, key=cv2.contourArea)) <= 30
            continue
        x, y, bw, bh = cv2.boundingRect(max(cs, key=cv2.contourArea))
        assert (x + x0, y + y0, bw, bh) == det.box
