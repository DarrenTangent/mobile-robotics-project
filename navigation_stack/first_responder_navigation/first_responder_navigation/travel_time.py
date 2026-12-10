"""Cost Service core: estimated driving time between two poses (CLAUDE.md section 6).

1. Per-cell speed from the Nav2 global costmap, matching Regulated Pure
   Pursuit's cost regulation: full speed in open space, slower near
   obstacles, impassable where the padded car cannot fit.
2. Dijkstra outward from the start cell, summing time per cell.
3. The grid ignores heading, so also take Dubins length / max speed from the
   start pose to the goal pose, and return the larger estimate.

Dijkstra fields are cached until the costmap content changes (Nav2 republishes
an unchanged costmap twice a second; that keeps the cache). Edge times are
symmetric, so a field from either end answers a request: many goals from the
car's pose share one field, and many viewpoints to one exit share the exit's field.

With SciPy installed (apt install python3-scipy) the search runs in C through
scipy.sparse.csgraph, several times faster; without it, the pure-Python search
below gives the same times.

ROS-free so it can be unit-tested anywhere.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass

import numpy as np

from . import dubins

try:  # optional C search; same results as the Python one
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra as _csgraph_dijkstra
except (ImportError, AttributeError):  # pragma: no cover - missing, or an old scipy that breaks on newer numpy
    csr_matrix = _csgraph_dijkstra = None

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


def speed_graph(speed: np.ndarray, resolution: float):
    """Sparse graph of the passable cells (8-connected, edge = travel time), for the
    SciPy search. None if SciPy is missing."""
    if csr_matrix is None:
        return None
    rows, cols = speed.shape
    passable = speed > 0
    inv = np.where(passable, 1.0 / np.maximum(speed, 1e-9), 0.0)
    idx = np.arange(rows * cols).reshape(rows, cols)
    src, dst, w = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):  # each undirected neighbour pair once
        r0, r1 = slice(0, rows - dr), slice(dr, rows)
        c0, c1 = (slice(0, cols - dc), slice(dc, cols)) if dc >= 0 else (slice(-dc, cols), slice(0, cols + dc))
        ok = passable[r0, c0] & passable[r1, c1]
        dist = resolution * math.hypot(dr, dc)
        src.append(idx[r0, c0][ok])
        dst.append(idx[r1, c1][ok])
        w.append(dist * 0.5 * (inv[r0, c0][ok] + inv[r1, c1][ok]))
    src, dst, w = np.concatenate(src), np.concatenate(dst), np.concatenate(w)
    n = rows * cols
    return csr_matrix((np.concatenate([w, w]), (np.concatenate([src, dst]), np.concatenate([dst, src]))),
                      shape=(n, n))


def dijkstra_times(speed: np.ndarray, resolution: float, start: tuple[int, int],
                   start_ok: np.ndarray | None = None, graph=None) -> np.ndarray:
    """Seconds to reach every cell from `start` (row, col), 8-connected.

    `start_ok` marks extra cells the search may use (near the real car, which
    can sit closer to an obstacle than a planned path would pass).
    `graph` (from speed_graph) uses SciPy's C search when the start cell is passable
    and no escape cells are needed; otherwise the Python search below runs.
    """
    rows, cols = speed.shape
    if graph is not None and start_ok is None and speed[start] > 0:
        t = _csgraph_dijkstra(graph, directed=True, indices=start[0] * cols + start[1])
        return np.asarray(t, dtype=float).reshape(rows, cols)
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


def approach_blocked(free_at, goal, rho: float, length: float, body_offsets=(0.0,), n_curvatures: int = 9,
                     step: float = 0.05) -> bool:
    """True if a forward-only car cannot arrive at `goal`: every arc it could arrive on
    (curvature from full left to full right) runs into non-free space within `length`
    metres behind the goal. Catches poses such as "close to a wall, facing away from it",
    which the grid search (no heading) and the Dubins length (no obstacles) both miss.

    free_at(x, y) -> bool; body_offsets: points along the car's axis to test (m ahead of base_link).
    """
    x, y, th = goal
    for k in np.linspace(-1.0 / rho, 1.0 / rho, n_curvatures):
        s = step
        clear = True
        while s <= length + 1e-9 and clear:
            if abs(k) < 1e-9:
                px, py, ph = x - s * math.cos(th), y - s * math.sin(th), th
            else:
                ph = th - k * s
                px, py = x + (math.sin(ph) - math.sin(th)) / k, y - (math.cos(ph) - math.cos(th)) / k
            clear = all(free_at(px + o * math.cos(ph), py + o * math.sin(ph)) for o in body_offsets)
            s += step
        if clear:
            return False
    return True


class TravelTimeEstimator:
    def __init__(self, model: SpeedModel, minimum_turning_radius: float, *, time_scale: float = 1.0,
                 fixed_overhead_s: float = 0.0, start_escape_radius: float = 0.3, cache_size: int = 8,
                 approach_length: float | None = None, body_offsets=(0.0,)):
        self.model = model
        self.approach_length = minimum_turning_radius if approach_length is None else approach_length
        self.body_offsets = tuple(body_offsets)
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
        self._seen: Counter = Counter()
        self._graph = None
        self.fields_computed = 0

    def set_costmap(self, costs: np.ndarray, resolution: float, origin_xy: tuple[float, float]) -> bool:
        """costs: uint8 [rows, cols], row 0 at origin_y (Nav2 costmap_raw layout).
        An identical costmap (Nav2 republishes it twice a second) keeps the cached fields."""
        costs = np.asarray(costs, dtype=np.uint8)
        origin = (float(origin_xy[0]), float(origin_xy[1]))
        if (self.costs is not None and costs.shape == self.costs.shape and float(resolution) == self.resolution
                and origin == self.origin and np.array_equal(costs, self.costs)):
            return False
        self.costs = costs
        self.resolution = float(resolution)
        self.origin = (float(origin_xy[0]), float(origin_xy[1]))
        self.speed = speed_field(self.costs, self.model)
        self._graph = speed_graph(self.speed, self.resolution)
        self._cache.clear()
        self._seen.clear()
        return True

    @property
    def backend(self) -> str:
        return "scipy" if csr_matrix is not None else "python"

    @property
    def ready(self) -> bool:
        return self.costs is not None

    def cell(self, x: float, y: float):
        """(row, col) of a world point, or None off the map."""
        col = int(math.floor((x - self.origin[0]) / self.resolution))
        row = int(math.floor((y - self.origin[1]) / self.resolution))
        rows, cols = self.costs.shape
        return (row, col) if 0 <= row < rows and 0 <= col < cols else None

    def _field(self, source):
        """Seconds from `source` to every cell. Edge times are symmetric, so the same field
        also gives the time from every cell TO `source`."""
        if source in self._cache:
            self._cache.move_to_end(source)
            return self._cache[source]
        start_ok = None
        if self.speed[source] <= 0:  # the real car can sit closer to an obstacle than a path may pass
            start_ok = self._near(source) & (self.costs < INSCRIBED)
        field = dijkstra_times(self.speed, self.resolution, source, start_ok, self._graph)
        self.fields_computed += 1
        self._cache[source] = field
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return field

    def _free_at(self, x: float, y: float) -> bool:
        c = self.cell(x, y)
        return c is not None and self.speed[c] > 0

    def _near(self, cell):
        rows, cols = self.costs.shape
        rr, cc = np.ogrid[:rows, :cols]
        return (rr - cell[0]) ** 2 + (cc - cell[1]) ** 2 <= (self.start_escape_radius / self.resolution) ** 2

    def _time_from_start(self, field, s) -> float:
        """Time between a goal-sourced field and start cell s, letting the car escape the
        too-close cells around s at the slowest regulated speed."""
        if self.speed[s] > 0:
            return float(field[s])
        ok = self._near(s) & (self.speed > 0) & np.isfinite(field)
        if not np.any(ok):
            return math.inf
        rr, cc = np.nonzero(ok)
        dist = np.hypot(rr - s[0], cc - s[1]) * self.resolution
        return float(np.min(field[rr, cc] + dist / self.model.min_regulated_vel))

    def estimate(self, start, goal) -> tuple[str, float]:
        """start, goal: (x, y, yaw) in the costmap frame. Returns (status, seconds)."""
        if not self.ready:
            return NOT_READY, 0.0
        if not all(math.isfinite(v) for v in (*start, *goal)):
            return INVALID_REQUEST, 0.0
        s, g = self.cell(start[0], start[1]), self.cell(goal[0], goal[1])
        if s is None or g is None or self.costs[s] >= INSCRIBED or self.speed[g] <= 0:
            return UNREACHABLE, 0.0
        if self.approach_length > 0 and approach_blocked(self._free_at, goal, self.rho, self.approach_length,
                                                         self.body_offsets, step=self.resolution):
            return UNREACHABLE, 0.0
        # Search from whichever end is already cached, else from the end asked about more
        # often (many viewpoints -> one exit: search once from the exit).
        self._seen[s] += 1
        self._seen[g] += 1
        if s in self._cache or (g not in self._cache and self._seen[s] >= self._seen[g]):
            t_grid = float(self._field(s)[g])
        else:
            t_grid = self._time_from_start(self._field(g), s)
        if not math.isfinite(t_grid):
            return UNREACHABLE, 0.0
        t_dubins = dubins.shortest_length(tuple(start), tuple(goal), self.rho) / self.model.max_linear_vel
        return OK, max(t_grid, t_dubins) * self.time_scale + self.fixed_overhead_s
