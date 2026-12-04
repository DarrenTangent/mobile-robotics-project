"""Keep-out zones and Cost Service estimates. ROS-free."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from first_responder_navigation.params import load_yaml  # noqa: E402
from first_responder_navigation.travel_time import (  # noqa: E402
    INSCRIBED, LETHAL, MAX_NON_OBSTACLE, NOT_READY, OK, UNKNOWN, UNREACHABLE, SpeedModel,
    TravelTimeEstimator, speed_field)
from first_responder_navigation.zones import (  # noqa: E402
    KEEPOUT, keepout_colours, keepout_mask, zone_center, zone_polygons)

ARENA = load_yaml(PKG / "config" / "robot.yaml")["arena"]
RES = 0.05
MODEL = SpeedModel(max_linear_vel=0.5, min_regulated_vel=0.15, inscribed_radius=0.125,
                   inflation_cost_scaling_factor=5.0, cost_scaling_dist=0.5, cost_scaling_gain=1.0,
                   passable_clearance=0.2)


def nav2_costs(occ: np.ndarray, inflation_radius=0.55) -> np.ndarray:
    """Nav2-style costs from a boolean obstacle grid (brute-force distance, small grids only)."""
    rows, cols = occ.shape
    obs = np.argwhere(occ)
    rr, cc = np.mgrid[:rows, :cols]
    d = np.full(occ.shape, np.inf)
    for r, c in obs:
        d = np.minimum(d, np.hypot(rr - r, cc - c) * RES)
    costs = np.zeros(occ.shape, dtype=np.uint8)
    band = (d > MODEL.inscribed_radius) & (d <= inflation_radius)
    costs[band] = np.round(MAX_NON_OBSTACLE * np.exp(-MODEL.inflation_cost_scaling_factor
                                                     * (d[band] - MODEL.inscribed_radius)))
    costs[d <= MODEL.inscribed_radius] = INSCRIBED
    costs[occ] = LETHAL
    return costs


def estimator(costs):
    est = TravelTimeEstimator(MODEL, minimum_turning_radius=0.9)
    est.set_costmap(costs, RES, (0.0, 0.0))
    return est


class TestZones(unittest.TestCase):
    def polys(self, origin=(0.0, 0.0, 0.0)):
        return zone_polygons(ARENA["width"], ARENA["length"], ARENA["zone_size"], ARENA["corners"], origin)

    def test_zone_positions_follow_launch_parameters(self):
        p = self.polys()
        z = ARENA["zone_size"]
        bl = next(c for k, c in ARENA["corners"].items() if k == "bottom_left")
        tr = next(c for k, c in ARENA["corners"].items() if k == "top_right")
        np.testing.assert_allclose(zone_center(p[bl]), (z / 2, z / 2))
        np.testing.assert_allclose(zone_center(p[tr]), (ARENA["width"] - z / 2, ARENA["length"] - z / 2))
        # Rotating the arena origin moves the zones with it.
        q = self.polys((1.0, 2.0, math.pi / 2))
        np.testing.assert_allclose(zone_center(q[bl]), (1.0 - z / 2, 2.0 + z / 2), atol=1e-9)

    def test_keepout_before_and_after_exit_known(self):
        self.assertEqual(sorted(keepout_colours("red", None)), ["blue", "green", "yellow"])
        self.assertEqual(sorted(keepout_colours("red", "green")), ["blue", "yellow"])
        self.assertEqual(sorted(keepout_colours("red", "red")), ["blue", "green", "yellow"])  # start is never exit

    def test_mask_marks_only_keepout_zones(self):
        polys = self.polys((0.3, -0.2, 0.4))
        grid, x0, y0 = keepout_mask(polys, keepout_colours("red", "blue"), RES)

        def value_at(x, y):
            return grid[int((y - y0) / RES), int((x - x0) / RES)]

        for colour in ("green", "yellow"):
            self.assertEqual(value_at(*zone_center(polys[colour])), KEEPOUT, colour)
        for colour in ("red", "blue"):
            self.assertEqual(value_at(*zone_center(polys[colour])), 0, colour)
        area = (grid == KEEPOUT).sum() * RES * RES
        self.assertAlmostEqual(area, 2 * ARENA["zone_size"] ** 2, delta=0.1)


class TestTravelTime(unittest.TestCase):
    def test_not_ready_without_costmap(self):
        est = TravelTimeEstimator(MODEL, 0.9)
        self.assertEqual(est.estimate((0, 0, 0), (1, 0, 0))[0], NOT_READY)

    def test_open_space_straight_line(self):
        est = estimator(np.zeros((40, 100), dtype=np.uint8))
        status, t = est.estimate((0.5, 1.0, 0.0), (4.5, 1.0, 0.0))
        self.assertEqual(status, OK)
        self.assertAlmostEqual(t, 4.0 / MODEL.max_linear_vel, delta=0.15)

    def test_heading_matters_via_dubins(self):
        est = estimator(np.zeros((100, 100), dtype=np.uint8))
        _, ahead = est.estimate((2.5, 2.5, 0.0), (3.5, 2.5, 0.0))
        _, behind = est.estimate((2.5, 2.5, math.pi), (3.5, 2.5, 0.0))   # must loop round
        self.assertGreater(behind, ahead + 2.0)

    def test_slower_near_obstacles(self):
        occ = np.zeros((20, 20), dtype=bool)
        occ[10, 10] = True
        v = speed_field(nav2_costs(occ), MODEL)
        self.assertEqual(v[0, 0], MODEL.max_linear_vel)
        self.assertLess(v[10, 16], MODEL.max_linear_vel)     # 0.3 m away: regulated
        self.assertEqual(v[10, 12], 0.0)                      # 0.1 m away: car cannot fit

    def test_wall_with_gap_too_narrow_is_unreachable(self):
        occ = np.zeros((60, 100), dtype=bool)
        occ[:, 50] = True
        occ[28:32, 50] = False                                # 0.2 m gap: far too narrow
        est = estimator(nav2_costs(occ))
        self.assertEqual(est.estimate((1.0, 1.5, 0.0), (4.0, 1.5, 0.0))[0], UNREACHABLE)

    def test_detour_costs_more_than_straight_line(self):
        occ = np.zeros((80, 100), dtype=bool)
        occ[:50, 50] = True                                   # wall with an opening at the top
        est = estimator(nav2_costs(occ))
        status, t = est.estimate((1.0, 0.5, 0.0), (4.0, 0.5, 0.0))
        self.assertEqual(status, OK)
        # Shortest detour: up to the wall's end plus clearance (y = 2.5 + 0.2), then down again.
        detour = 2 * math.hypot(1.5, 2.2) / MODEL.max_linear_vel
        self.assertGreater(t, detour)
        self.assertLess(t, 1.5 * detour)

    def test_goal_in_obstacle_or_unknown_or_off_map(self):
        costs = np.zeros((40, 40), dtype=np.uint8)
        costs[20, 20] = LETHAL
        costs[5, 30] = UNKNOWN
        est = estimator(costs)
        self.assertEqual(est.estimate((0.3, 0.3, 0), (1.025, 1.025, 0))[0], UNREACHABLE)
        self.assertEqual(est.estimate((0.3, 0.3, 0), (1.525, 0.275, 0))[0], UNREACHABLE)
        self.assertEqual(est.estimate((0.3, 0.3, 0), (5.0, 5.0, 0))[0], UNREACHABLE)

    def test_car_parked_close_to_an_obstacle_can_still_leave(self):
        occ = np.zeros((40, 80), dtype=bool)
        occ[20, 20] = True
        costs = nav2_costs(occ)
        start = (20 * RES + 0.025, 23 * RES + 0.025, 0.0)     # 0.15 m from the obstacle
        self.assertEqual(speed_field(costs, MODEL)[23, 20], 0.0)
        self.assertEqual(estimator(costs).estimate(start, (3.5, 1.0, 0.0))[0], OK)

    def test_hypothetical_start_and_cache(self):
        est = estimator(np.zeros((40, 100), dtype=np.uint8))
        a = est.estimate((1.0, 1.0, 0.0), (4.0, 1.0, 0.0))
        b = est.estimate((1.0, 1.0, 0.0), (4.0, 1.0, 0.0))
        self.assertEqual(a, b)
        self.assertEqual(len(est._cache), 1)
        est.set_costmap(np.zeros((40, 100), dtype=np.uint8), RES, (0.0, 0.0))
        self.assertEqual(len(est._cache), 0)                  # new map, stale fields dropped

    def test_large_arena_is_fast_enough(self):
        import time
        est = estimator(np.zeros((int(10 / RES), int(7 / RES)), dtype=np.uint8))
        t0 = time.perf_counter()
        est.estimate((0.75, 0.75, 0.0), (6.25, 9.25, 0.0))
        self.assertLess(time.perf_counter() - t0, 2.0)


class TestDubinsCopy(unittest.TestCase):
    def test_matches_prototype(self):
        proto = PKG.parent / "hybrid_astar" / "dubins.py"
        if not proto.exists():
            self.skipTest("hybrid_astar prototype not present")
        self.assertEqual((PKG / "first_responder_navigation" / "dubins.py").read_bytes(), proto.read_bytes(),
                         "dubins.py drifted from hybrid_astar/dubins.py: keep them identical")


if __name__ == "__main__":
    unittest.main()
