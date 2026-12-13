import numpy as np
from panda_vision_servo.detection import detect_red


def image(box=None, colour=(255, 0, 0)):
    img = np.full((480, 640, 3), 90, np.uint8)
    if box:
        x, y, w, h = box
        img[y:y + h, x:x + w] = colour
    return img


def test_nothing_visible():
    assert detect_red(image()) is None


def test_other_colour_ignored():
    assert detect_red(image((300, 230, 40, 40), (0, 0, 255))) is None


def test_centred_target():
    # ROI is x 256..384, y 96..408, so its centre is (320, 252)
    d = detect_red(image((300, 232, 40, 40)))
    assert abs(d.err_x) <= 2 and abs(d.err_y) <= 2
    assert abs(d.width - 40) <= 4


def test_error_sign():
    d = detect_red(image((340, 300, 30, 30)))
    assert d.err_x > 0 and d.err_y > 0
