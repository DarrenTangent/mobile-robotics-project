"""The YOLO model behind one call: BGR image in, boxes out.

Uses Ultralytics, so the same code runs .pt (PyTorch), .onnx and TensorRT .engine weights.
NMS is class-agnostic: one physical card gives one box, so a THREAT card cannot also keep an
overlapping HOSTAGE box. Confidence here is only the floor for keeping a box at all; whether a
card's class is trusted is decided later (core.py), so a weak box can still be reported as UNKNOWN.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Detection:
    cls_id: int
    name: str                                   # model class name, e.g. 'THREAT', 'star'
    conf: float
    box: Tuple[float, float, float, float]      # x1, y1, x2, y2 in pixels of the input image


class YoloDetector:
    def __init__(self, weights: str, imgsz: int = 640, min_conf: float = 0.25, iou: float = 0.5,
                 device: Optional[str] = None, half: bool = False):
        from ultralytics import YOLO            # imported here so tests without torch still load this module
        self.model = YOLO(weights, task='detect')
        self.names: Dict[int, str] = dict(self.model.names)
        self.imgsz, self.min_conf, self.iou = imgsz, min_conf, iou
        self.device, self.half = (device or None), half

    def __call__(self, bgr: np.ndarray) -> List[Detection]:
        extra = {'half': True} if self.half else {}     # only when asked: newer Ultralytics warns on half=
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.min_conf, iou=self.iou, agnostic_nms=True,
                               device=self.device, verbose=False, **extra)[0]
        return [Detection(int(c), self.names[int(c)], float(s), tuple(float(v) for v in b))
                for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
