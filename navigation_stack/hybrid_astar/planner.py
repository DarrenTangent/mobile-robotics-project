"""Hybrid-A* planner for a forward-only car (Dubins motion model).

Mirrors Nav2 SmacPlannerHybrid closely enough that tuned parameters transfer:

- Search state is continuous (x, y, theta), binned into (cell x, cell y,
  heading bin) so each bin is expanded once.
- Each expansion drives one primitive of length `primitive_length`: full left,
  straight, or full right at `minimum_turning_radius`. No reversing.
- Edge cost = length x (1 + cost_penalty x normalised costmap cost), times
  `non_straight_penalty` for turns and `(1 + change_penalty)` when switching
  turn direction.
- Heuristic = max(obstacle-aware 2D distance to goal, obstacle-free Dubins
  length). Both are close underestimates of the true cost (the 2D grid term
  can be off by about a cell, as in Nav2).
- Analytic expansion: near the goal, periodically try a direct Dubins path to
  the exact goal pose and accept it if the whole footprint stays free.

Not yet here (TODO): path smoothing, and reusing the search between replans.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

import dubins
from collision import FootprintChecker
from config import Config
from costmap import INSCRIBED, LETHAL, MAX_NON_OBSTACLE, UNKNOWN, Costmap


@dataclass
class PlanResult:
    success: bool
    reason: str
    poses: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))  # (N, 3) x, y, theta
    expansions: int = 0
    planning_time: float = 0.0

    @property
    def length(self) -> float:
        if len(self.poses) < 2:
            return 0.0
        return float(np.sum(np.hypot(np.diff(self.poses[:, 0]), np.diff(self.poses[:, 1]))))


def _wrap(a: float) -> float:
    return math.remainder(a, 2 * math.pi)


class HybridAStar:
    def __init__(self, costmap: Costmap, cfg: Config):
        self.costmap = costmap
        self.cfg = cfg
        self.v, self.p = cfg.vehicle, cfg.planner
        self.rho = self.v.minimum_turning_radius
        self.checker = FootprintChecker(costmap, self.v)
        self.n_bins = self.p.angle_quantization_bins
        # Primitive substeps so the swept footprint is checked at most every resolution * 2.
        self.n_sub = max(1, math.ceil(self.p.primitive_length / (2 * costmap.resolution)))
        self.curvatures = (1.0 / self.rho, 0.0, -1.0 / self.rho)  # left, straight, right

    # ------------------------------------------------------------------ #
    def plan(self, start, goal) -> PlanResult:
        t0 = time.perf_counter()
        start, goal = tuple(map(float, start)), tuple(map(float, goal))

        if not self.checker.is_free(start):
            return PlanResult(False, "start pose is in collision or off the map")
        if not self.checker.is_free(goal):
            return PlanResult(False, "goal pose is in collision, in keep-out or unknown space")

        h2d = self._obstacle_heuristic(goal)
        sx, sy = self.costmap.world_to_cell(start[0], start[1])
        if not np.isfinite(h2d[sy, sx]):
            return PlanResult(False, "goal is not reachable from start (2D search)",
                              planning_time=time.perf_counter() - t0)

        # Node storage: parallel lists. Each node keeps the substep poses that reach it.
        poses = [start]
        parents = [-1]
        g_costs = [0.0]
        curv = [0.0]
        segments: list[list[tuple]] = [[start]]
        closed: dict[tuple, float] = {}
        open_heap = [(self._h(start, goal, h2d), 0, 0)]
        counter = 1
        expansions = 0
        res = self.costmap.resolution

        while open_heap:
            if expansions >= self.p.max_iterations:
                return self._fail("max_iterations reached", expansions, t0)
            if time.perf_counter() - t0 > self.p.max_planning_time:
                return self._fail("max_planning_time reached", expansions, t0)

            _, _, idx = heapq.heappop(open_heap)
            pose = poses[idx]
            key = self._key(pose)
            if key in closed and closed[key] <= g_costs[idx]:
                continue
            closed[key] = g_costs[idx]
            expansions += 1

            # Goal tolerance fallback.
            if (math.hypot(pose[0] - goal[0], pose[1] - goal[1]) <= self.p.goal_xy_tolerance
                    and abs(_wrap(pose[2] - goal[2])) <= self.p.goal_yaw_tolerance):
                return self._success(idx, parents, segments, [], expansions, t0)

            # Analytic expansion: try a direct Dubins shot to the exact goal.
            dist = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
            if dist <= self.p.analytic_expansion_max_length:
                interval = max(1, int(dist / res / self.p.analytic_expansion_ratio))
                if expansions % interval == 0:
                    shot = dubins.shortest_path(pose, goal, self.rho).sample(res)
                    if self.checker.path_is_free(shot[1:]):
                        return self._success(idx, parents, segments, [tuple(p) for p in shot[1:]],
                                             expansions, t0)

            # Expand primitives.
            for k in self.curvatures:
                sub = self._drive(pose, k)
                end = sub[-1]
                if self._key(end) in closed:
                    continue
                if not all(self.checker.is_free(p) for p in sub):
                    continue
                g = g_costs[idx] + self._edge_cost(end, k, curv[idx])
                h = self._h(end, goal, h2d)
                if not np.isfinite(h):
                    continue
                poses.append(end)
                parents.append(idx)
                g_costs.append(g)
                curv.append(k)
                segments.append(sub)
                heapq.heappush(open_heap, (g + h, counter, len(poses) - 1))
                counter += 1

        return self._fail("no path: search space exhausted", expansions, t0)

    # ------------------------------------------------------------------ #
    def _key(self, pose):
        ix, iy = self.costmap.world_to_cell(pose[0], pose[1])
        it = int(round((pose[2] % (2 * math.pi)) / (2 * math.pi) * self.n_bins)) % self.n_bins
        return int(ix), int(iy), it

    def _drive(self, pose, k):
        """Substep poses along one primitive of curvature k."""
        x, y, th = pose
        ds = self.p.primitive_length / self.n_sub
        out = []
        for _ in range(self.n_sub):
            if k == 0.0:
                x, y = x + ds * math.cos(th), y + ds * math.sin(th)
            else:
                th2 = th + k * ds
                x, y = x + (math.sin(th2) - math.sin(th)) / k, y - (math.cos(th2) - math.cos(th)) / k
                th = th2
            out.append((x, y, th))
        return out

    def _edge_cost(self, end, k, parent_k):
        ix, iy = self.costmap.world_to_cell(end[0], end[1])
        c = int(self.costmap.data[iy, ix])
        c = 0 if c >= UNKNOWN else min(c, INSCRIBED)
        cost = self.p.primitive_length * (1.0 + self.p.cost_penalty * c / MAX_NON_OBSTACLE)
        if k != 0.0:
            cost *= self.p.non_straight_penalty
            if parent_k != 0.0 and math.copysign(1, k) != math.copysign(1, parent_k):
                cost *= 1.0 + self.p.change_penalty
        return cost

    def _h(self, pose, goal, h2d):
        ix, iy = self.costmap.world_to_cell(pose[0], pose[1])
        h_obs = h2d[iy, ix]
        if not np.isfinite(h_obs):
            return math.inf
        return max(h_obs, dubins.shortest_length(pose, goal, self.rho))

    def _obstacle_heuristic(self, goal) -> np.ndarray:
        """8-connected Dijkstra distance (m) from the goal cell over cells base_link can occupy."""
        cm = self.costmap
        passable = ~cm.is_blocked_value(cm.data) & (cm.obstacle_distance >= self.v.base_link_clearance)
        h, w = cm.data.shape
        dist = np.full((h, w), np.inf)
        gx, gy = cm.world_to_cell(goal[0], goal[1])
        gx, gy = int(gx), int(gy)
        dist[gy, gx] = 0.0
        heap = [(0.0, gx, gy)]
        r = cm.resolution
        steps = [(1, 0, r), (-1, 0, r), (0, 1, r), (0, -1, r),
                 (1, 1, r * math.sqrt(2)), (1, -1, r * math.sqrt(2)),
                 (-1, 1, r * math.sqrt(2)), (-1, -1, r * math.sqrt(2))]
        while heap:
            d, x, y = heapq.heappop(heap)
            if d > dist[y, x]:
                continue
            for dx, dy, c in steps:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and passable[ny, nx]:
                    nd = d + c
                    if nd < dist[ny, nx]:
                        dist[ny, nx] = nd
                        heapq.heappush(heap, (nd, nx, ny))
        # Octile distance can exceed true Euclidean by ~8 %; scale so it never overestimates.
        return dist / 1.0824

    def _success(self, idx, parents, segments, tail, expansions, t0) -> PlanResult:
        chain = []
        while idx != -1:
            chain.append(segments[idx])
            idx = parents[idx]
        pts = [p for seg in reversed(chain) for p in seg] + tail
        return PlanResult(True, "ok", np.array(pts), expansions, time.perf_counter() - t0)

    def _fail(self, reason, expansions, t0) -> PlanResult:
        return PlanResult(False, reason, expansions=expansions, planning_time=time.perf_counter() - t0)


__all__ = ["HybridAStar", "PlanResult", "LETHAL"]
