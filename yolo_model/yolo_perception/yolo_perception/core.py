"""One frame in, contract-ready results out. No ROS here, so it is tested with plain pytest.

    YOLO boxes ─┬─ target cards ─ depth in box ─ camera point ─ map point ─> StandeeDetection (x, y, class)
                ├─ star ──────── colour reader ─ StarVoter (per run) ──────> ExitClue (once per run)
                └─ floor_square ─ colour reader ─ depth ─ camera point ─┬─> odom point ──> SheetDetection (Mapping)
                                                                        └─> range, bearing from base_link
                                                                            ──> landmark observation (Localisation)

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
from .geometry import apply, box_depth, pixel_to_camera, range_bearing, scale_box
from .star_colour import COLOURS, CONTRACT_CODE, PRESETS, UNKNOWN, ReaderParams, StarVoter, read_star_in_frame

# Model class name -> StandeeDetection.target_class (0 is UNKNOWN).
TARGET_CLASS = {'SAFE': 1, 'INJURED': 2, 'HOSTAGE': 3, 'THREAT': 4}
STAR, FLOOR = 'star', 'floor_square'


@dataclass
class CoreParams:
    report_conf: float = 0.5                    # card class trusted at or above this confidence ...
    class_conf: Dict[str, float] = field(default_factory=lambda: {'THREAT': 0.6})   # ... or this, per class
    star_conf: float = 0.25                     # star boxes below this are not read
    sheet_conf: float = 0.5                     # floor_square boxes below this are not read (Mapping uses 0.5)
    max_range_m: float = 3.0                    # agreed with Mapping's yolo_range_m; recheck on the test recording
    sheet_max_range_m: float = 3.0              # floor sheets farther than this are not reported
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
    """One floor sheet (corner exit square) seen in this frame. x, y are filled when the sheet
    frame transform (odom) is known; range/bearing when the robot frame (base_link) is known."""
    colour: str                                 # RED / YELLOW / GREEN / BLUE
    color_code: int                             # 1 RED, 2 BLUE, 3 GREEN, 4 YELLOW (ExitClue numbering)
    conf: float
    range_m: float                              # from the camera
    box: Sequence[float]
    x: Optional[float] = None                   # in the sheet frame (odom)
    y: Optional[float] = None
    landmark_range: Optional[float] = None      # from base_link, metres
    landmark_bearing: Optional[float] = None    # radians, positive to the left


@dataclass
class FrameResult:
    standees: List[Standee] = field(default_factory=list)
    sheets: List[Sheet] = field(default_factory=list)
    star_colours: List[str] = field(default_factory=list)   # this frame's per-star readings
    star_boxes: List[tuple] = field(default_factory=list)   # the box of each reading, same order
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

    def _sheet(self, det: Detection, bgr, depth, K, T_sheet_cam, T_base_cam, res: FrameResult):
        colour = read_star_in_frame(bgr, det.box, self.sheet_params).colour
        if colour == UNKNOWN:
            res.dropped['sheet colour unknown'] += 1
            return None
        if depth is None or K is None:
            res.dropped['sheet: no depth or camera info'] += 1
            return None
        z, _ = box_depth(depth, scale_box(det.box, bgr.shape[:2], depth.shape[:2]), self.p.depth_inner,
                         min_valid_frac=self.p.min_valid_frac)
        if z is None:
            res.dropped['sheet: bad depth'] += 1
            return None
        x1, y1, x2, y2 = det.box
        p_cam = pixel_to_camera((x1 + x2) / 2, (y1 + y2) / 2, z, K)
        rng = float(np.linalg.norm(p_cam))
        if rng > self.p.sheet_max_range_m:
            res.dropped['sheet: too far'] += 1
            return None
        s = Sheet(colour, CONTRACT_CODE[colour], det.conf, rng, det.box)
        if T_sheet_cam is not None:
            p = apply(T_sheet_cam, p_cam)
            s.x, s.y = float(p[0]), float(p[1])
        else:
            res.dropped['sheet: no odom transform'] += 1
        if T_base_cam is not None:
            s.landmark_range, s.landmark_bearing = range_bearing(apply(T_base_cam, p_cam))
        else:
            res.dropped['sheet: no base_link transform'] += 1
        return s

    def process(self, t: float, bgr: np.ndarray, detections: List[Detection], depth: Optional[np.ndarray] = None,
                K: Optional[np.ndarray] = None, T_map_cam: Optional[np.ndarray] = None,
                T_sheet_cam: Optional[np.ndarray] = None, T_base_cam: Optional[np.ndarray] = None) -> FrameResult:
        """t: capture time in seconds; bgr: the image YOLO ran on; depth: metres (any resolution);
        K: 3x3 intrinsics of bgr; T_map_cam / T_sheet_cam / T_base_cam: 4x4 camera-optical -> map /
        odom / base_link transforms at time t (None when unknown; that output is then skipped)."""
        res = FrameResult()
        best_sheet = {}                         # colour -> Sheet: one per colour per frame, the most confident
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
                res.star_boxes.append(tuple(d.box))
                decided = self.voter.add(colour, t)
                if decided:
                    res.exit_colour = decided
            elif d.name == FLOOR and d.conf >= self.p.sheet_conf:
                s = self._sheet(d, bgr, depth, K, T_sheet_cam, T_base_cam, res)
                if s is not None and (s.colour not in best_sheet or s.conf > best_sheet[s.colour].conf):
                    best_sheet[s.colour] = s
        res.sheets = sorted(best_sheet.values(), key=lambda s: s.color_code)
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
