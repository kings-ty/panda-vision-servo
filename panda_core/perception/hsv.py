"""The existing HSV red detector, wrapped. detection.py itself is not moved or changed."""
from typing import Optional

import cv2
import numpy as np
from panda_vision_servo.detection import ROI, Detection, detect_red

__all__ = ["ROI", "Detection", "detect_red", "red_mask"]


def red_mask(rgb: np.ndarray, roi_only: bool = True) -> np.ndarray:
    """(H, W) bool mask with the same thresholds and morphology as detect_red."""
    h, w = rgb.shape[:2]
    y0, y1, x0, x1 = (int(h * ROI[0]), int(h * ROI[1]), int(w * ROI[2]), int(w * ROI[3])) \
        if roi_only else (0, h, 0, w)
    hsv = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255)) | cv2.inRange(
        hsv, (170, 70, 50), (180, 255, 255))
    kernel = np.ones((3, 3), np.uint8)
    m = cv2.dilate(cv2.erode(m, kernel), kernel, iterations=2)
    out = np.zeros((h, w), bool)
    out[y0:y1, x0:x1] = m > 0
    return out


def detect(rgb: np.ndarray, min_area: float = 30.0) -> tuple[Optional[Detection], np.ndarray]:
    """detect_red's result unchanged, plus the mask it was computed from."""
    return detect_red(rgb, min_area), red_mask(rgb)
