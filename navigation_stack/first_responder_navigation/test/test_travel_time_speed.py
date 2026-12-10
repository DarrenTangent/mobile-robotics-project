"""Cost Service speed-ups: SciPy search matches the Python one; unchanged costmaps keep the cache."""

import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from first_responder_navigation import travel_time as tt  # noqa: E402
from first_responder_navigation.travel_time import (  # noqa: E402
    SpeedModel, TravelTimeEstimator, dijkstra_times, speed_field, speed_graph)

MODEL = SpeedModel(max_linear_vel=0.5, min_regulated_vel=0.15, cost_scaling_dist=0.5, cost_scaling_gain=1.0,
                   inflation_cost_scaling_factor=5.0, inscribed_radius=0.165, passable_clearance=0.2)


def arena(seed=0, rows=140, cols=200):
    rng = np.random.default_rng(seed)
    costs = np.zeros((rows, cols), dtype=np.uint8)
    costs[0, :] = costs[-1, :] = costs[:, 0] = costs[:, -1] = 254
    for _ in range(12):
        r, c = rng.integers(10, rows - 20), rng.integers(10, cols - 20)
        costs[r:r + rng.integers(4, 14), c:c + rng.integers(4, 14)] = 254
    return costs


def free_cell(speed, rng):
    rr, cc = np.nonzero(speed > 0)
    i = rng.integers(len(rr))
    return int(rr[i]), int(cc[i])


@unittest.skipIf(tt.csr_matrix is None, "SciPy not installed")
class TestScipyMatchesPython(unittest.TestCase):
    def test_same_times(self):
        rng = np.random.default_rng(1)
        for seed in range(4):
            speed = speed_field(arena(seed), MODEL)
            graph = speed_graph(speed, 0.05)
            for _ in range(3):
                start = free_cell(speed, rng)
                py = dijkstra_times(speed, 0.05, start)
                sp = dijkstra_times(speed, 0.05, start, graph=graph)
                np.testing.assert_array_equal(np.isfinite(py), np.isfinite(sp))
                ok = np.isfinite(py)
                np.testing.assert_allclose(sp[ok], py[ok], rtol=1e-9, atol=1e-9)

    def test_escape_start_still_uses_python(self):
        speed = speed_field(arena(0), MODEL)
        graph = speed_graph(speed, 0.05)
        blocked = tuple(int(v) for v in np.argwhere(speed == 0)[0])
        ok = np.zeros_like(speed, dtype=bool)
        ok[blocked] = True
        a = dijkstra_times(speed, 0.05, blocked, ok)
        b = dijkstra_times(speed, 0.05, blocked, ok, graph)
        np.testing.assert_array_equal(a, b)


class TestCacheKeptForSameCostmap(unittest.TestCase):
    def test_unchanged_costmap_keeps_fields(self):
        est = TravelTimeEstimator(MODEL, 0.9, approach_length=0.0)
        costs = arena(2)
        self.assertTrue(est.set_costmap(costs, 0.05, (0.0, 0.0)))
        est.estimate((1.0, 1.0, 0.0), (8.0, 5.0, 0.0))
        n = est.fields_computed
        self.assertFalse(est.set_costmap(costs.copy(), 0.05, (0.0, 0.0)))  # Nav2 republish, same content
        est.estimate((1.0, 1.0, 0.0), (8.0, 5.0, 0.0))
        self.assertEqual(est.fields_computed, n)

    def test_changed_costmap_clears_fields(self):
        est = TravelTimeEstimator(MODEL, 0.9, approach_length=0.0)
        costs = arena(2)
        est.set_costmap(costs, 0.05, (0.0, 0.0))
        est.estimate((1.0, 1.0, 0.0), (8.0, 5.0, 0.0))
        n = est.fields_computed
        changed = costs.copy()
        changed[70, 100] = 254
        self.assertTrue(est.set_costmap(changed, 0.05, (0.0, 0.0)))
        est.estimate((1.0, 1.0, 0.0), (8.0, 5.0, 0.0))
        self.assertEqual(est.fields_computed, n + 1)


if __name__ == "__main__":
    unittest.main()
