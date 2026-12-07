"""Best visiting order for a set of goals, from a travel-time matrix. ROS-free.

times[i][j] is the estimated time from point i to point j (seconds, math.inf if
unreachable). Point 0 is the car's current pose; the route starts there, visits
every reachable goal once and does not return (an open path).

Up to EXACT_LIMIT goals the order is exact (Held-Karp dynamic programming);
above that it is nearest-neighbour improved by 2-opt, which is usually close.
"""

import itertools
import math
from typing import List, Sequence, Tuple

EXACT_LIMIT = 12  # 2^12 * 12^2 ~ 0.6 M steps: well under a second in Python


def route_time(times: Sequence[Sequence[float]], order: Sequence[int]) -> float:
    """Total time of 0 -> order[0] -> order[1] ... (order holds goal indices >= 1)."""
    path = [0] + list(order)
    return sum(times[a][b] for a, b in zip(path, path[1:]))


def reachable_goals(times: Sequence[Sequence[float]]) -> Tuple[List[int], List[int]]:
    """(goals reachable from the start, goals that are not). A goal counts as reachable
    only if the start can get to it directly; legs between goals may still be inf."""
    goals = range(1, len(times))
    ok = [g for g in goals if math.isfinite(times[0][g])]
    return ok, [g for g in goals if g not in ok]


def _held_karp(times, goals: List[int]) -> List[int]:
    n = len(goals)
    best = {}  # (visited bitmask, last index into goals) -> (time, previous last)
    for k, g in enumerate(goals):
        best[(1 << k, k)] = (times[0][g], -1)
    for size in range(2, n + 1):
        for subset in itertools.combinations(range(n), size):
            mask = sum(1 << k for k in subset)
            for last in subset:
                prev_mask = mask & ~(1 << last)
                options = [(best[(prev_mask, p)][0] + times[goals[p]][goals[last]], p)
                           for p in subset if p != last and (prev_mask, p) in best]
                if options:
                    best[(mask, last)] = min(options)
    full = (1 << n) - 1
    ends = [k for k in range(n) if (full, k) in best]
    if not ends:  # no finite route through all goals: fall back to a greedy order
        return _nearest_then_2opt(times, goals)
    last = min(ends, key=lambda k: best[(full, k)][0])
    order, mask = [], full
    while last != -1:
        order.append(goals[last])
        mask, last = mask & ~(1 << last), best[(mask, last)][1]
    return order[::-1]


def _nearest_then_2opt(times, goals: List[int]) -> List[int]:
    order, here, left = [], 0, set(goals)
    while left:
        here = min(left, key=lambda g: times[here][g])
        order.append(here)
        left.remove(here)
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for j in range(i + 1, len(order)):
                candidate = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                if route_time(times, candidate) < route_time(times, order) - 1e-9:
                    order, improved = candidate, True
    return order


def best_order(times: Sequence[Sequence[float]]) -> Tuple[List[int], float, List[int]]:
    """(order of goal indices, total seconds, goals left out as unreachable).

    Total is math.inf if no finite route through every reachable goal exists.
    """
    goals, dropped = reachable_goals(times)
    if not goals:
        return [], 0.0, dropped
    order = _held_karp(times, goals) if len(goals) <= EXACT_LIMIT else _nearest_then_2opt(times, goals)
    return order, route_time(times, order), dropped
