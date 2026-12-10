"""Shared fixtures: a synthetic camera, frame and detections (no model, no ROS)."""
import cv2
import numpy as np
import pytest

from yolo_perception.detector import Detection

H, W = 384, 640
K = np.array([[500.0, 0, 320], [0, 500.0, 192], [0, 0, 1]])
# Camera optical frame -> map, robot at (1, 2) facing map +x: optical z (forward) = map x,
# optical x (right) = map -y, optical y (down) = map -z; camera 0.3 m above the floor.
T_MAP_CAM = np.array([[0, 0, 1, 1.0], [-1, 0, 0, 2.0], [0, -1, 0, 0.3], [0, 0, 0, 1]], float)


def star_image(colour_bgr, box=(500, 40, 560, 100)):
    """White frame with a filled star-like blob of one colour inside `box`."""
    img = np.full((H, W, 3), 230, np.uint8)
    x1, y1, x2, y2 = box
    cx, cy, r = (x1 + x2) // 2, (y1 + y2) // 2, (x2 - x1) // 2 - 4
    pts = []
    for k in range(10):
        a = np.pi / 2 + k * np.pi / 5
        rr = r if k % 2 == 0 else r * 0.5
        pts.append((cx + rr * np.cos(a), cy - rr * np.sin(a)))
    cv2.fillPoly(img, [np.array(pts, np.int32)], colour_bgr)
    return img


@pytest.fixture
def depth_2m():
    return np.full((H, W), 2.0, np.float32)


def det(name, conf, box, cls_id=0):
    return Detection(cls_id, name, conf, tuple(float(v) for v in box))
