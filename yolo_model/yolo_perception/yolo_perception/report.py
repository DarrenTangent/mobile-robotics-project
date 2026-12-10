"""Target report for the judges: turn many standee sightings into at most 12 lines of
`CLASS, x_cm, y_cm`. Plain Python (no ROS) so it can be tested on its own.

Rules it follows (docs/scoring-transcription.txt, section 3.4, and the latest answer-file instruction in docs/challenge-requirements.md):
  - one file on the car, written with no human editing; judges read it after the run
  - only the first 12 lines count, so the best-supported targets go first
  - two lines for the same target can be voided, so sightings close together are merged
  - judges' frame: origin at the red corner, +x along the short edge (638 cm),
    +y along the long edge (972 cm), positions in whole centimetres
"""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field
from statistics import median
from typing import Dict, List, Optional, Tuple

# StandeeDetection.target_class -> name in the report. 0 (UNKNOWN) has no name.
CLASS_NAMES = {1: 'SAFE', 2: 'INJURED', 3: 'HOSTAGE', 4: 'THREAT'}
NAME_TO_CLASS = {v: k for k, v in CLASS_NAMES.items()}
MAX_REPORTS = 12


@dataclass
class ReportParams:
    merge_radius_m: float = 0.5      # a sighting this close to a target's position is the same target
    min_votes: int = 3               # sightings with a known class needed before a target is reported
    unknown_as: str = ''             # class name for targets only ever seen as UNKNOWN; '' = leave them out
    max_reports: int = MAX_REPORTS
    # map frame (metres) -> judges' frame: rotate by yaw, optionally mirror y, then shift
    origin_x_m: float = 0.0          # where the map origin is in the judges' frame
    origin_y_m: float = 0.0
    yaw_deg: float = 0.0             # angle of the map +x axis measured from the judges' +x axis
    flip_y: bool = False             # mirror if the judges' axes turn the other way from the map's
    court_x_cm: float = 638.0
    court_y_cm: float = 972.0
    court_margin_cm: float = 50.0    # further outside the court than this = a bad position, dropped


@dataclass
class Track:
    xs: List[float] = field(default_factory=list)
    ys: List[float] = field(default_factory=list)
    votes: Dict[int, int] = field(default_factory=dict)   # known class -> count
    unknown: int = 0
    last_t: float = 0.0

    @property
    def x(self) -> float:
        return median(self.xs)

    @property
    def y(self) -> float:
        return median(self.ys)

    @property
    def known(self) -> int:
        return sum(self.votes.values())

    def add(self, x: float, y: float, cls: int, t: float):
        self.xs.append(x)
        self.ys.append(y)
        if cls in CLASS_NAMES:
            self.votes[cls] = self.votes.get(cls, 0) + 1
        else:
            self.unknown += 1
        self.last_t = t

    def absorb(self, other: 'Track'):
        self.xs += other.xs
        self.ys += other.ys
        for c, n in other.votes.items():
            self.votes[c] = self.votes.get(c, 0) + n
        self.unknown += other.unknown
        self.last_t = max(self.last_t, other.last_t)

    def best_class(self) -> Optional[int]:
        if not self.votes:
            return None
        return max(self.votes, key=lambda c: (self.votes[c], -c))


@dataclass
class Entry:
    name: str
    x_cm: int
    y_cm: int
    support: int        # sightings behind it (for logs; not written to the file)
    agreement: float    # share of known-class votes that agree with `name`
    map_x: float
    map_y: float

    def line(self) -> str:
        return f'{self.name}, {self.x_cm}, {self.y_cm}'


class TargetReport:
    def __init__(self, params: Optional[ReportParams] = None):
        self.p = params or ReportParams()
        if self.p.unknown_as and self.p.unknown_as not in NAME_TO_CLASS:
            raise ValueError(f'unknown_as must be one of {sorted(NAME_TO_CLASS)} or empty')
        self.tracks: List[Track] = []

    def reset(self):
        self.tracks = []

    def add(self, x: float, y: float, cls: int, t: float = 0.0):
        """One StandeeDetection: map-frame metres and target_class 0-4."""
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        best, best_d = None, self.p.merge_radius_m
        for tr in self.tracks:
            d = math.hypot(tr.x - x, tr.y - y)
            if d <= best_d:
                best, best_d = tr, d
        if best is None:
            best = Track()
            self.tracks.append(best)
        best.add(x, y, cls, t)

    def _merge_close(self):
        # Medians drift as sightings arrive, so two tracks of one target can end up close.
        merged = True
        while merged:
            merged = False
            for i in range(len(self.tracks)):
                for j in range(i + 1, len(self.tracks)):
                    a, b = self.tracks[i], self.tracks[j]
                    if math.hypot(a.x - b.x, a.y - b.y) <= self.p.merge_radius_m:
                        a.absorb(b)
                        del self.tracks[j]
                        merged = True
                        break
                if merged:
                    break

    def to_judges_cm(self, x: float, y: float) -> Tuple[float, float]:
        if self.p.flip_y:
            y = -y
        a = math.radians(self.p.yaw_deg)
        xr = math.cos(a) * x - math.sin(a) * y
        yr = math.sin(a) * x + math.cos(a) * y
        return (xr + self.p.origin_x_m) * 100.0, (yr + self.p.origin_y_m) * 100.0

    def _on_court(self, xc: float, yc: float) -> Optional[Tuple[int, int]]:
        m = self.p.court_margin_cm
        if not (-m <= xc <= self.p.court_x_cm + m and -m <= yc <= self.p.court_y_cm + m):
            return None
        xc = min(max(xc, 0.0), self.p.court_x_cm)
        yc = min(max(yc, 0.0), self.p.court_y_cm)
        return int(round(xc)), int(round(yc))

    def entries(self) -> List[Entry]:
        """The lines to report, best-supported first, at most max_reports."""
        self._merge_close()
        known, unknown_only = [], []
        for tr in self.tracks:
            x, y = tr.x, tr.y
            pos = self._on_court(*self.to_judges_cm(x, y))
            if pos is None:
                continue
            c = tr.best_class()
            if c is not None and tr.known >= self.p.min_votes:
                known.append((tr.votes[c], tr.known, tr.last_t,
                              Entry(CLASS_NAMES[c], pos[0], pos[1], tr.known + tr.unknown,
                                    tr.votes[c] / tr.known, x, y)))
            elif c is None and self.p.unknown_as and tr.unknown >= self.p.min_votes:
                unknown_only.append((tr.unknown, 0, tr.last_t,
                                     Entry(self.p.unknown_as, pos[0], pos[1], tr.unknown, 0.0, x, y)))
        # Most agreeing votes first, then most known votes, then most recently seen.
        known.sort(key=lambda k: k[:3], reverse=True)
        unknown_only.sort(key=lambda k: k[:3], reverse=True)
        return [k[3] for k in known + unknown_only][:self.p.max_reports]

    def text(self) -> str:
        return ''.join(e.line() + '\n' for e in self.entries())


def write_atomic(path: str, text: str):
    """Write the whole file or nothing: a crash mid-write never leaves a half file for the judges."""
    path = os.path.expanduser(path)
    folder = os.path.dirname(path) or '.'
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix='.report_', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', newline='\n') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
