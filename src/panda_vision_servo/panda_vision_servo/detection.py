"""Red-object detection (no ROS dependency, so it can be unit tested)."""
from typing import NamedTuple, Optional

import cv2
import numpy as np

# Region of interest as fractions of the image: y0, y1, x0, x1
ROI = (0.2, 0.85, 0.4, 0.6)


class Detection(NamedTuple):
    err_x: float  # px, box centre relative to the ROI centre
    err_y: float
    width: float  # px
    box: tuple  # x, y, w, h in full-image pixels


def detect_red(rgb: np.ndarray, min_area: float = 30.0) -> Optional[Detection]:
    h, w = rgb.shape[:2]
    y0, y1, x0, x1 = int(h * ROI[0]), int(h * ROI[1]), int(w * ROI[2]), int(w * ROI[3])
    hsv = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255)) | cv2.inRange(
        hsv, (170, 70, 50), (180, 255, 255))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(cv2.erode(mask, kernel), kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) <= min_area:
        return None
    x, y, bw, bh = cv2.boundingRect(largest)
    return Detection(
        err_x=x + bw / 2 - (x1 - x0) / 2,
        err_y=y + bh / 2 - (y1 - y0) / 2,
        width=float(bw),
        box=(x + x0, y + y0, bw, bh),
    )
