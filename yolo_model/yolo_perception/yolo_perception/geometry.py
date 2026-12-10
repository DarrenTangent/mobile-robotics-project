"""Depth in a YOLO box -> 3D point in the camera optical frame -> point in another frame (map).

Plain numpy. Camera optical frame (ROS `*_optical` convention, like the ZED left image):
x right, y down, z forward, in metres.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def scale_box(box: Sequence[float], from_hw: Tuple[int, int], to_hw: Tuple[int, int]) -> Tuple[float, ...]:
    """Box in pixels of an image of size from_hw -> same box in an image of size to_hw.
    The ZED can publish depth at a lower resolution than the colour image."""
    sy, sx = to_hw[0] / from_hw[0], to_hw[1] / from_hw[1]
    x1, y1, x2, y2 = box
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def box_depth(depth: np.ndarray, box: Sequence[float], inner: float = 0.5, min_m: float = 0.2,
              max_m: float = 20.0, min_valid_frac: float = 0.3) -> Tuple[Optional[float], float]:
    """Median valid depth (metres) in the central part of a box.

    inner: fraction of the box width and height kept around its centre. 0.5 keeps the central
    half, away from the edges where the wall or floor behind the card shows through.
    Returns (depth, valid fraction); depth is None when too few pixels have valid depth
    (ZED marks invalid depth as NaN or +-inf). Never invents a value.
    """
    x1, y1, x2, y2 = box
    h, w = depth.shape[:2]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = max((x2 - x1) * inner / 2, 1.0), max((y2 - y1) * inner / 2, 1.0)
    xa, xb = int(max(0, np.floor(cx - hw))), int(min(w, np.ceil(cx + hw)))
    ya, yb = int(max(0, np.floor(cy - hh))), int(min(h, np.ceil(cy + hh)))
    patch = depth[ya:yb, xa:xb]
    if patch.size == 0:
        return None, 0.0
    ok = np.isfinite(patch) & (patch > min_m) & (patch < max_m)
    frac = float(ok.mean())
    if frac < min_valid_frac:
        return None, frac
    return float(np.median(patch[ok])), frac


def pixel_to_camera(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    """Pixel (u, v) with depth z (distance along the optical axis, as the ZED reports it)
    -> 3D point in the camera optical frame, using the pinhole model and intrinsics K (3x3)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])


def quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Unit quaternion -> 3x3 rotation matrix."""
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        raise ValueError('zero quaternion')
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def make_transform(translation: Sequence[float], quaternion: Sequence[float]) -> np.ndarray:
    """(tx, ty, tz) and (qx, qy, qz, qw) -> 4x4 matrix mapping child-frame points into the parent
    frame, which is what tf2 lookup_transform(parent, child, t) returns."""
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(*quaternion)
    T[:3, 3] = translation
    return T


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """4x4 transform applied to one 3D point."""
    return T[:3, :3] @ p + T[:3, 3]


def range_bearing(p_base: np.ndarray) -> Tuple[float, float]:
    """Point in the robot frame (base_link: x forward, y left, z up) -> (range, bearing) on the floor
    plane, as Localisation's EKF expects: range in metres from base_link, bearing in radians,
    positive to the left. Height is ignored (the EKF is 2D)."""
    return float(np.hypot(p_base[0], p_base[1])), float(np.arctan2(p_base[1], p_base[0]))
