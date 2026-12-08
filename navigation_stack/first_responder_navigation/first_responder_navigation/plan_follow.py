"""How closely the car followed the plan (ROS-free).

During a goal, every pose is compared with
  - the FIRST plan of the goal (the one you see in Foxglove when the goal starts), and
  - the plan current at that moment (replanning can move it).
A car that tracks well stays within a few cm of the current plan; a large deviation
from the first plan with a small one from the current plan means navigation
changed its mind (replanned), not that the car drifted off the line.
"""

import math
from typing import List, Optional, Sequence, Tuple

XY = Tuple[float, float]


def distance_to_path(path: Sequence[XY], x: float, y: float) -> float:
    """Shortest distance from (x, y) to the polyline `path` (inf if empty)."""
    if not path:
        return math.inf
    if len(path) == 1:
        return math.hypot(x - path[0][0], y - path[0][1])
    best = math.inf
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        dx, dy = x1 - x0, y1 - y0
        n = dx * dx + dy * dy
        t = 0.0 if n == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / n))
        best = min(best, math.hypot(x - (x0 + t * dx), y - (y0 + t * dy)))
    return best


class FollowStats:
    """Feed plans and poses during one goal; read the deviations afterwards."""

    def __init__(self):
        self.first: Optional[List[XY]] = None
        self.current: Optional[List[XY]] = None
        self.plans = 0
        self.dev_first: List[float] = []
        self.dev_current: List[float] = []

    def on_plan(self, path: List[XY]) -> None:
        if not path:
            return
        if self.first is None:
            self.first = path
        if path != self.current:
            self.plans += 1
        self.current = path

    def on_pose(self, x: float, y: float) -> None:
        if self.first is None:
            return
        self.dev_first.append(distance_to_path(self.first, x, y))
        self.dev_current.append(distance_to_path(self.current, x, y))

    @staticmethod
    def _summary(d: List[float]) -> Tuple[float, float]:
        return (max(d), sum(d) / len(d)) if d else (math.nan, math.nan)

    def summary(self) -> dict:
        mf, af = self._summary(self.dev_first)
        mc, ac = self._summary(self.dev_current)
        return {"max_first": mf, "mean_first": af, "max_current": mc, "mean_current": ac,
                "plans": self.plans, "poses": len(self.dev_first)}

    def line(self) -> str:
        s = self.summary()
        if not s["poses"]:
            return "plan follow: no plan or pose seen"
        return (f"plan follow: from the current plan max {s['max_current'] * 100:.0f} cm, mean "
                f"{s['mean_current'] * 100:.0f} cm; from the first plan max {s['max_first'] * 100:.0f} cm "
                f"({s['plans']} plan{'s' if s['plans'] != 1 else ''})")
