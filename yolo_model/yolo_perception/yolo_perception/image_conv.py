"""sensor_msgs/Image <-> numpy without cv_bridge (whose numpy/OpenCV builds often clash on the Jetson).

Works on anything with the Image fields (height, width, encoding, step, data, is_bigendian), so it
is tested without ROS. The ZED wrapper publishes colour as bgra8 and depth as 32FC1 metres
(or 16UC1 millimetres in its OpenNI depth mode).
"""
from __future__ import annotations

import sys

import cv2
import numpy as np

_COLOUR = {'bgr8': (3, None), 'rgb8': (3, cv2.COLOR_RGB2BGR), 'bgra8': (4, cv2.COLOR_BGRA2BGR),
           'rgba8': (4, cv2.COLOR_RGBA2BGR), 'mono8': (1, cv2.COLOR_GRAY2BGR)}


def _rows(msg, dtype, channels):
    """View msg.data as (height, width[, channels]), honouring row padding (step)."""
    item = np.dtype(dtype).itemsize * channels
    buf = np.frombuffer(msg.data, np.uint8)     # bytes, bytearray or array.array('B') (rclpy)
    rows = buf.reshape(msg.height, msg.step)[:, :msg.width * item]
    arr = rows.copy().view(dtype)
    if bool(msg.is_bigendian) != (sys.byteorder == 'big') and np.dtype(dtype).itemsize > 1:
        arr = arr.byteswap()
    return arr.reshape(msg.height, msg.width, channels) if channels > 1 else arr.reshape(msg.height, msg.width)


def image_to_bgr(msg) -> np.ndarray:
    enc = msg.encoding.lower()
    if enc not in _COLOUR:
        raise ValueError(f'unsupported colour encoding {msg.encoding!r}; expected one of {list(_COLOUR)}')
    channels, code = _COLOUR[enc]
    img = _rows(msg, np.uint8, channels)
    return img.copy() if code is None else cv2.cvtColor(img, code)


def depth_to_metres(msg) -> np.ndarray:
    """Depth image -> float32 metres. Invalid depth stays NaN/inf (32FC1) or becomes NaN (16UC1 zero)."""
    enc = msg.encoding.upper()
    if enc == '32FC1':
        return _rows(msg, np.float32, 1)
    if enc == '16UC1':
        mm = _rows(msg, np.uint16, 1).astype(np.float32)
        mm[mm == 0] = np.nan
        return mm / 1000.0
    raise ValueError(f'unsupported depth encoding {msg.encoding!r}; expected 32FC1 or 16UC1')


def bgr_to_image_fields(bgr: np.ndarray) -> dict:
    """Fields for a bgr8 sensor_msgs/Image (used for the optional debug image)."""
    h, w = bgr.shape[:2]
    return {'height': h, 'width': w, 'encoding': 'bgr8', 'is_bigendian': 0, 'step': w * 3,
            'data': np.ascontiguousarray(bgr).tobytes()}


def draw_overlay(bgr: np.ndarray, detections, result) -> np.ndarray:
    """Boxes, class, confidence and range, plus each star's colour reading, for RViz / rqt_image_view
    and the dashboard."""
    img = bgr.copy()
    ranges = {tuple(s.box): s.range_m for s in result.standees + result.sheets}
    star_reads = dict(zip(getattr(result, 'star_boxes', []), result.star_colours))
    for d in detections:
        x1, y1, x2, y2 = map(int, d.box)
        colour = (40, 40, 220) if d.name == 'star' else (200, 160, 40) if d.name == 'floor_square' else (36, 160, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        r = ranges.get(tuple(d.box))
        label = f'{d.name} {d.conf:.2f}' + (f' {r:.1f}m' if r is not None else '')
        if tuple(d.box) in star_reads:
            label += f' {star_reads[tuple(d.box)]}'          # the colour reader's verdict, UNKNOWN included
        cv2.putText(img, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    return img
