"""Visiting-order search (tour.py). ROS-free."""

import itertools
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from first_responder_navigation.tour import (  # noqa: E402
    EXACT_LIMIT, _nearest_then_2opt, best_order, route_time)

INF = math.inf


def random_times(n_goals, seed, asymmetric=True):
    rng = random.Random(seed)
    pts = [(rng.uniform(0, 9), rng.uniform(0, 6)) for _ in range(n_goals + 1)]
    n = len(pts)
    t = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                t[i][j] = math.dist(pts[i], pts[j]) / 0.5 + (rng.uniform(0, 2) if asymmetric else 0)
    return t


def brute_force(times):
    goals = range(1, len(times))
    return min(route_time(times, p) for p in itertools.permutations(goals))


class TestTour(unittest.TestCase):
    def test_exact_matches_brute_force(self):
        for seed in range(20):
            t = random_times(6, seed)
            order, total, dropped = best_order(t)
            self.assertEqual(sorted(order), list(range(1, 7)))
            self.assertAlmostEqual(total, brute_force(t))
            self.assertEqual(dropped, [])

    def test_uses_direction_dependent_times(self):
        # 0 -> 1 -> 2 is cheap, 0 -> 2 -> 1 is cheap only one way round.
        t = [[0, 1, 5], [9, 0, 1], [9, 50, 0]]
        self.assertEqual(best_order(t)[:2], ([1, 2], 2))

    def test_unreachable_goal_dropped(self):
        t = [[0, 2, INF], [2, 0, INF], [INF, INF, 0]]
        order, total, dropped = best_order(t)
        self.assertEqual((order, total, dropped), ([1], 2, [2]))

    def test_no_goals(self):
        self.assertEqual(best_order([[0.0]]), ([], 0.0, []))

    def test_large_sets_use_heuristic_and_stay_close(self):
        t = random_times(EXACT_LIMIT + 3, seed=1)
        order, total, _ = best_order(t)
        self.assertEqual(sorted(order), list(range(1, EXACT_LIMIT + 4)))
        greedy = _nearest_then_2opt(t, list(range(1, len(t))))
        self.assertLessEqual(total, route_time(t, greedy) + 1e-9)

    def test_heuristic_near_exact(self):
        worst = 0.0
        for seed in range(10):
            t = random_times(8, seed, asymmetric=False)
            exact = best_order(t)[1]
            heur = route_time(t, _nearest_then_2opt(t, list(range(1, 9))))
            worst = max(worst, heur / exact)
        self.assertLess(worst, 1.15)


if __name__ == "__main__":
    unittest.main()
