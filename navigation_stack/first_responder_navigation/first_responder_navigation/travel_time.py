"""Cost Service core: estimated driving time between two poses (CLAUDE.md section 6).

1. Per-cell speed from the Nav2 global costmap, matching Regulated Pure
   Pursuit's cost regulation: full speed in open space, slower near
   obstacles, impassable where the padded car cannot fit.
2. Dijkstra outward from the start cell, summing time per cell.
3. The grid ignores heading, so also take Dubins length / max speed from the
   start pose to the goal pose, and return the larger estimate.

The Dijkstra field from a start cell is cached per costmap update, because
the Mission Controller asks for many goals from the same start.

ROS-free so it can be unit-tested anywhere.
"""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import dubins

LETHAL, INSCRIBED, UNKNOWN = 254, 253, 255
MAX_NON_OBSTACLE = 252

OK, NOT_READY, UNREACHABLE, INVALID_REQUEST = "OK", "NOT_READY", "UNREACHABLE", "INVALID_REQUEST"


@dataclass(frozen=True)
class SpeedModel:
    max_linear_vel: float
    min_regulated_vel: float
    inscribed_radius: float
    inflation_cost_scaling_factor: float
    cost_scaling_dist: float
    cost_scaling_gain: float
    passable_clearance: float   # base_link must be at least this far from an obstacle


def obstacle_distance(costs: np.ndarray, m: SpeedModel) -> np.ndarray:
    """Distance (m) from each cell to the nearest obstacle, inverted from inflation cost."""
    c = costs.astype(float)
    d = np.full(c.shape, np.inf)                       # cost 0: beyond the inflation radius
    inflated = (c > 0) & (c <= MAX_NON_OBSTACLE)
    d[inflated] = m.inscribed_radius - np.log(c[inflated] / MAX_NON_OBSTACLE) / m.inflation_cost_scaling_factor
    d[c >= INSCRIBED] = 0.0                            # inscribed, lethal, unknown
    return d


def speed_field(costs: np.ndarray, m: SpeedModel) -> np.ndarray:
    """Speed (m/s) RPP would drive in each cell; 0 where base_link cannot go."""
    d = obstacle_distance(costs, m)
    scale = np.where(d < m.cost_scaling_dist, m.cost_scaling_gain * d / m.cost_scaling_dist, 1.0)
    v = np.clip(m.max_linear_vel * np.minimum(scale, 1.0), m.min_regulated_vel, m.max_linear_vel)
    v[(d < m.passable_clearance) | (costs >= INSCRIBED)] = 0.0
    return v


def dijkstra_times(speed: np.ndarray, resolution: float, start: tuple[int, int],
                   start_ok: np.ndarray | None = None) -> np.ndarray:
    """Seconds to reach every cell from `start` (row, col), 8-connected.

    `start_ok` marks extra cells the search may use (near the real car, which
    can sit closer to an obstacle than a planned path would pass).
    """
    rows, cols = speed.shape
    passable = speed > 0
    if start_ok is not None:
        passable = passable | start_ok
    inv = np.where(speed > 0, 1.0 / np.maximum(speed, 1e-9), 0.0)
    if start_ok is not None:  # escape cells: treat as the slowest regulated speed
        slow = 1.0 / max(float(speed[speed > 0].min()) if np.any(speed > 0) else 1.0, 1e-9)
        inv = np.where((speed <= 0) & start_ok, slow, inv)
    inv_l = inv.ravel().tolist()
    pass_l = passable.ravel().tolist()
    n = rows * cols
    t = [math.inf] * n
    s = start[0] * cols + start[1]
    t[s] = 0.0
    heap = [(0.0, s)]
    diag = resolution * math.sqrt(2.0)
    steps = [(-1, 0, resolution), (1, 0, resolution), (0, -1, resolution), (0, 1, resolution),
             (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag)]
    while heap:
        ti, i = heapq.heappop(heap)
        if ti > t[i]:
            continue
        r, c = divmod(i, cols)
        for dr, dc, dist in steps:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                j = nr * cols + nc
                if pass_l[j]:
                    tj = ti + dist * 0.5 * (inv_l[i] + inv_l[j])
                    if tj < t[j]:
                        t[j] = tj
                        heapq.heappush(heap, (tj, j))
    return np.array(t).reshape(rows, cols)


class TravelTimeEstimator:
    def __init__(self, model: SpeedModel, minimum_turning_radius: float, *, time_scale: float = 1.0,
                 fixed_overhead_s: float = 0.0, start_escape_radius: float = 0.3, cache_size: int = 8):
        self.model = model
        self.rho = minimum_turning_radius
        self.time_scale = time_scale
        self.fixed_overhead_s = fixed_overhead_s
        self.start_escape_radius = start_escape_radius
        self.cache_size = cache_size
        self.costs = None
        self.speed = None
        self.resolution = None
        self.origin = None
        self._cache: OrderedDict = OrderedDict()

    def set_costmap(self, costs: np.ndarray, resolution: float, origin_xy: tuple[float, float]) -> None:
        """costs: uint8 [rows, cols], row 0 at origin_y (Nav2 costmap_raw layout)."""
        self.costs = np.asarray(costs, dtype=np.uint8)
        self.resolution = float(resolution)
        self.origin = (float(origin_xy[0]), float(origin_xy[1]))
        self.speed = speed_field(self.costs, self.model)
        self._cache.clear()

    @property
    def ready(self) -> bool:
        return self.costs is not None

    def cell(self, x: float, y: float):
        """(row, col) of a world point, or None off the map."""
        col = int(math.floor((x - self.origin[0]) / self.resolution))
        row = int(math.floor((y - self.origin[1]) / self.resolution))
        rows, cols = self.costs.shape
        return (row, col) if 0 <= row < rows and 0 <= col < cols else None

    def _field(self, start_cell):
        if start_cell in self._cache:
            self._cache.move_to_end(start_cell)
            return self._cache[start_cell]
        rows, cols = self.costs.shape
        rr, cc = np.ogrid[:rows, :cols]
        near = (rr - start_cell[0]) ** 2 + (cc - start_cell[1]) ** 2 <= (self.start_escape_radius / self.resolution) ** 2
        start_ok = near & (self.costs < INSCRIBED)
        field = dijkstra_times(self.speed, self.resolution, start_cell, start_ok)
        self._cache[start_cell] = field
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return field

    def estimate(self, start, goal) -> tuple[str, float]:
        """start, goal: (x, y, yaw) in the costmap frame. Returns (status, seconds)."""
        if not self.ready:
            return NOT_READY, 0.0
        if not all(math.isfinite(v) for v in (*start, *goal)):
            return INVALID_REQUEST, 0.0
        s, g = self.cell(start[0], start[1]), self.cell(goal[0], goal[1])
        if s is None or g is None or self.costs[s] >= INSCRIBED or self.speed[g] <= 0:
            return UNREACHABLE, 0.0
        t_grid = float(self._field(s)[g])
        if not math.isfinite(t_grid):
            return UNREACHABLE, 0.0
        t_dubins = dubins.shortest_length(tuple(start), tuple(goal), self.rho) / self.model.max_linear_vel
        return OK, max(t_grid, t_dubins) * self.time_scale + self.fixed_overhead_s
