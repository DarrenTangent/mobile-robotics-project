"""One frame in, contract-ready results out. No ROS here, so it is tested with plain pytest.

    YOLO boxes ─┬─ target cards ─ depth in box ─ camera point ─ map point ─> StandeeDetection (x, y, class)
                ├─ star ──────── colour reader ─ StarVoter (per run) ──────> ExitClue (once per run)
                └─ floor_square ─ colour reader ─ depth ─ map point ───────> sheets (no topic yet)

Rules that keep wrong data off the contract topics:
  - no depth, no intrinsics or no transform -> the standee is not published (never a guessed position)
  - beyond max_range_m -> not published (class and depth get unreliable far away)
  - card confidence below its class threshold -> published with class UNKNOWN (contract: it may update
    a track, but the controller needs a valid class before reporting it)
  - the exit colour is decided once per run by StarVoter; reset_run() starts again for a new run.
    The star reading needs neither depth nor localisation.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .detector import Detection
from .geometry import apply, box_depth, pixel_to_camera, scale_box
from .star_colour import COLOURS, PRESETS, UNKNOWN, ReaderParams, StarVoter, read_star_in_frame

# Model class name -> StandeeDetection.target_class (0 is UNKNOWN).
TARGET_CLASS = {'SAFE': 1, 'INJURED': 2, 'HOSTAGE': 3, 'THREAT': 4}
STAR, FLOOR = 'star', 'floor_square'


@dataclass
class CoreParams:
    report_conf: float = 0.5                    # card class trusted at or above this confidence ...
    class_conf: Dict[str, float] = field(default_factory=lambda: {'THREAT': 0.6})   # ... or this, per class
    star_conf: float = 0.25                     # star boxes below this are not read
    sheet_conf: float = 0.5                     # floor_square boxes below this are not read
    max_range_m: float = 6.0                    # [TUNE] after measuring range on the test recording
    depth_inner: float = 0.5                    # central fraction of the box used for depth
    min_valid_frac: float = 0.3                 # fraction of that area that must have valid depth
    voter_window_s: float = 3.0
    voter_min_votes: int = 5
    voter_min_agree: float = 0.8


@dataclass
class Standee:
    x: float                                    # metres, in the frame of T_map_cam (map)
    y: float
    target_class: int                           # 0 UNKNOWN, 1 SAFE, 2 INJURED, 3 HOSTAGE, 4 THREAT
    name: str                                   # model class name (even when target_class is 0)
    conf: float
    range_m: float
    box: Sequence[float]


@dataclass
class Sheet:
    colour: str                                 # RED / YELLOW / GREEN / BLUE
    x: float
    y: float
    conf: float
    range_m: float
    box: Sequence[float]


@dataclass
class FrameResult:
    standees: List[Standee] = field(default_factory=list)
    sheets: List[Sheet] = field(default_factory=list)
    star_colours: List[str] = field(default_factory=list)   # this frame's per-star readings
    exit_colour: Optional[str] = None           # set only on the frame the voter decides
    dropped: Counter = field(default_factory=Counter)        # why boxes were not published


class PerceptionCore:
    def __init__(self, params: Optional[CoreParams] = None, star_params: Optional[ReaderParams] = None,
                 sheet_params: Optional[ReaderParams] = None):
        self.p = params or CoreParams()
        self.star_params = star_params or PRESETS['star']
        self.sheet_params = sheet_params or PRESETS['floor_square']
        self.reset_run()

    def reset_run(self) -> None:
        """Forget star votes and any decided exit colour (a new mission run started)."""
        self.voter = StarVoter(self.p.voter_window_s, self.p.voter_min_votes, self.p.voter_min_agree)

    @property
    def exit_colour(self) -> Optional[str]:
        return self.voter.decided

    def class_threshold(self, name: str) -> float:
        return self.p.class_conf.get(name, self.p.report_conf)

    def _locate(self, det: Detection, image_hw, depth, K, T, res: FrameResult):
        """Box -> (map point, range) or None, counting the reason when it fails."""
        if depth is None:
            res.dropped['no depth image'] += 1
            return None
        if K is None:
            res.dropped['no camera info'] += 1
            return None
        if T is None:
            res.dropped['no transform'] += 1
            return None
        z, _ = box_depth(depth, scale_box(det.box, image_hw, depth.shape[:2]), self.p.depth_inner,
                         min_valid_frac=self.p.min_valid_frac)
        if z is None:
            res.dropped['bad depth'] += 1
            return None
        x1, y1, x2, y2 = det.box
        p_cam = pixel_to_camera((x1 + x2) / 2, (y1 + y2) / 2, z, K)
        rng = float(np.linalg.norm(p_cam))
        if rng > self.p.max_range_m:
            res.dropped['too far'] += 1
            return None
        return apply(T, p_cam), rng

    def process(self, t: float, bgr: np.ndarray, detections: List[Detection], depth: Optional[np.ndarray] = None,
                K: Optional[np.ndarray] = None, T_map_cam: Optional[np.ndarray] = None) -> FrameResult:
        """t: capture time in seconds; bgr: the image YOLO ran on; depth: metres (any resolution);
        K: 3x3 intrinsics of bgr; T_map_cam: 4x4 camera-optical -> map transform at time t."""
        res = FrameResult()
        hw = bgr.shape[:2]
        for d in detections:
            if d.name in TARGET_CLASS:
                loc = self._locate(d, hw, depth, K, T_map_cam, res)
                if loc is not None:
                    p, rng = loc
                    cls = TARGET_CLASS[d.name] if d.conf >= self.class_threshold(d.name) else 0
                    res.standees.append(Standee(float(p[0]), float(p[1]), cls, d.name, d.conf, rng, d.box))
            elif d.name == STAR and d.conf >= self.p.star_conf:
                colour = read_star_in_frame(bgr, d.box, self.star_params).colour
                res.star_colours.append(colour)
                decided = self.voter.add(colour, t)
                if decided:
                    res.exit_colour = decided
            elif d.name == FLOOR and d.conf >= self.p.sheet_conf:
                colour = read_star_in_frame(bgr, d.box, self.sheet_params).colour
                if colour == UNKNOWN:
                    res.dropped['sheet colour unknown'] += 1
                    continue
                loc = self._locate(d, hw, depth, K, T_map_cam, res)
                if loc is not None:
                    p, rng = loc
                    res.sheets.append(Sheet(colour, float(p[0]), float(p[1]), d.conf, rng, d.box))
        return res


def parse_class_conf(text: str) -> Dict[str, float]:
    """'THREAT=0.6,INJURED=0.4' -> {'THREAT': 0.6, 'INJURED': 0.4} (ROS parameters cannot be dicts)."""
    out = {}
    for item in filter(None, (s.strip() for s in (text or '').split(','))):
        name, _, value = item.partition('=')
        if name not in TARGET_CLASS or not value:
            raise ValueError(f'class_conf: expected NAME=value with NAME in {list(TARGET_CLASS)}, got {item!r}')
        out[name] = float(value)
    return out


__all__ = ['COLOURS', 'CoreParams', 'FrameResult', 'PerceptionCore', 'Sheet', 'Standee', 'TARGET_CLASS',
           'parse_class_conf']
