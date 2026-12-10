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
    KEEPOUT, bounds_from_params, keepout_colours, keepout_mask, layout_zones, zone_containing,
    zones_param_file)

ZONES = load_yaml(PKG / "config" / "arena_zones.yaml")["/**"]["ros__parameters"]
BOUNDS = bounds_from_params(ZONES)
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


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


class TestZones(unittest.TestCase):
    def test_layout_matches_mapping_frame(self):
        bounds, exits = layout_zones(7.0, 10.0, 1.5, "red", "yellow", "green", side_is_left=False,
                                     ahead_along_long_wall=True)
        self.assertEqual(centre(bounds["red"]), (0.0, 0.0))            # origin at the start-zone centre
        self.assertEqual(centre(bounds["yellow"]), (8.5, 0.0))         # +x towards the ahead zone
        self.assertEqual(centre(bounds["green"]), (0.0, -5.5))         # right = -y
        self.assertEqual(centre(bounds["blue"]), (8.5, -5.5))          # the leftover colour is diagonal
        self.assertNotIn("red", exits)                                 # the start is never an exit
        # Round trip through the parameter file format the Mission Controller reads.
        import yaml
        text = zones_param_file(bounds, exits)
        self.assertEqual(bounds_from_params(yaml.safe_load(text)["/**"]["ros__parameters"]), bounds)

    def test_any_start_zone_in_the_room(self):
        from first_responder_navigation.zones import ROOM_CORNERS, room_axes
        # Zone centres in the room seen from above (red bottom-left, x along the 6.38 m wall).
        room = {c: (0.75 + x * 4.88, 0.75 + y * 8.22) for c, (x, y) in ROOM_CORNERS.items()}

        def turn(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

        for start in ROOM_CORNERS:
            for facing in ("short", "long"):
                bounds, _ = layout_zones(6.38, 9.72, 1.5, start, *room_axes(start, facing))
                m = {c: centre(b) for c, b in bounds.items()}
                self.assertEqual(m[start], (0.0, 0.0))                 # the car starts at (0,0)
                # The map is the room turned and shifted, never mirrored.
                for a in ROOM_CORNERS:
                    for b in ROOM_CORNERS:
                        self.assertAlmostEqual(math.dist(m[a], m[b]), math.dist(room[a], room[b]), places=3)
                self.assertGreater(turn(m["red"], m["yellow"], m["blue"]), 0, (start, facing))
        self.assertEqual(room_axes("red"), ("yellow", "green", True, False))
        # The shipped files are these layouts.
        for start in ROOM_CORNERS:
            f = load_yaml(PKG / "config" / f"arena_zones_{start}.yaml")["/**"]["ros__parameters"]
            self.assertEqual(bounds_from_params(f), layout_zones(6.38, 9.72, 1.5, start, *room_axes(start))[0])
    def test_default_is_mappings_court_frame(self):
        # The run's default zone file is Mapping's court frame: (0,0) = the red zone's corner.
        from first_responder_navigation.zones import court_layout
        arena = load_yaml(PKG.parents[1] / "mapping_package" / "config" / "arena.yaml")
        self.assertEqual(arena["first_wall"], "short")
        # The real sheets: 0.76 m along x, 1.07 m along y (zone_length_m along the long walls).
        self.assertEqual((arena["zone_width_m"], arena["zone_length_m"]), (0.76, 1.07))
        bounds, _ = court_layout(arena["court_width_m"], arena["court_length_m"], arena["corner_zones_ccw"],
                                 arena["zone_width_m"], arena["zone_length_m"])
        self.assertEqual(BOUNDS, bounds)
        self.assertEqual(BOUNDS["red"], (0.0, 0.0, 0.76, 1.07))
        # Exit poses: car centre on the sheet centre (base_link 0.085 m behind), facing along y.
        from first_responder_navigation.zones import exit_poses_from_params
        exits = exit_poses_from_params(ZONES)
        for colour, want in (("red", (0.38, 0.62, -math.pi / 2)), ("blue", (6.0, 9.1, math.pi / 2))):
            for got, w in zip(exits[colour], want):
                self.assertAlmostEqual(got, w, places=3)
        self.assertEqual(bounds_from_params(load_yaml(PKG / "config" / "arena_zones_court.yaml")["/**"]["ros__parameters"]),
                         BOUNDS)

    def test_layout_rejects_repeated_colours(self):
        with self.assertRaises(ValueError):
            layout_zones(7, 10, 1.5, "red", "red", "blue", True, True)

    def test_start_zone_inference_matches_mission_controller(self):
        self.assertEqual(zone_containing(BOUNDS, 0.0, 0.0), "red")
        self.assertIsNone(zone_containing(BOUNDS, 3.0, -2.0))         # between zones: wait
        overlapping = {**BOUNDS, "blue": BOUNDS["red"]}
        self.assertIsNone(zone_containing(overlapping, 0.0, 0.0))     # ambiguous: wait

    def test_bad_bounds_rejected(self):
        with self.assertRaises(ValueError):
            bounds_from_params({**ZONES, "red_zone_bounds": [1.0, 0.0, 0.0, 1.0]})
        with self.assertRaises(ValueError):
            bounds_from_params({k: v for k, v in ZONES.items() if not k.startswith("blue")})

    def test_keepout_before_and_after_exit_known(self):
        self.assertEqual(sorted(keepout_colours("red", None)), ["blue", "green", "yellow"])
        self.assertEqual(sorted(keepout_colours("red", "green")), ["blue", "yellow"])
        self.assertEqual(sorted(keepout_colours("red", "red")), ["blue", "green", "yellow"])  # start is never exit

    def test_mask_marks_only_keepout_zones(self):
        grid, x0, y0 = keepout_mask(BOUNDS, keepout_colours("red", "blue"), RES)

        def value_at(x, y):
            return grid[int((y - y0) / RES), int((x - x0) / RES)]

        for colour in ("green", "yellow"):
            self.assertEqual(value_at(*centre(BOUNDS[colour])), KEEPOUT, colour)
        for colour in ("red", "blue"):
            self.assertEqual(value_at(*centre(BOUNDS[colour])), 0, colour)
        area = (grid == KEEPOUT).sum() * RES * RES
        self.assertAlmostEqual(area, 2 * 0.76 * 1.07, delta=0.2)   # two real sheets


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
        self.assertEqual(len(est._cache), 1)                  # same map republished: fields kept
        changed = np.zeros((40, 100), dtype=np.uint8)
        changed[20, 50] = 254
        est.set_costmap(changed, RES, (0.0, 0.0))
        self.assertEqual(len(est._cache), 0)                  # new map, stale fields dropped

    def test_reverse_direction_reuses_one_field(self):
        """Many viewpoints -> one exit: one search from the exit, same answers as forward."""
        occ = np.zeros((60, 100), dtype=bool)
        occ[10:50, 50] = True
        costs = nav2_costs(occ)
        starts = [(0.5 + 0.4 * i, 0.5 + 0.3 * (i % 4), 0.3 * i) for i in range(6)]
        exit_pose = (4.5, 2.5, 0.0)
        fresh = []
        for s in starts:  # each forward estimate on its own estimator
            fresh.append(estimator(costs).estimate(s, exit_pose)[1])
        est = estimator(costs)
        est.estimate(starts[0], exit_pose)       # exit seen once ...
        shared = [est.estimate(s, exit_pose)[1] for s in starts]
        self.assertLessEqual(est.fields_computed, 2)
        np.testing.assert_allclose(shared, fresh, rtol=1e-6)

    def test_start_close_to_obstacle_via_goal_field(self):
        occ = np.zeros((40, 80), dtype=bool)
        occ[20, 20] = True
        costs = nav2_costs(occ)
        start = (20 * RES + 0.025, 23 * RES + 0.025, 0.0)     # 0.15 m from the obstacle
        goal = (3.5, 1.0, 0.0)
        forward = estimator(costs).estimate(start, goal)
        est = estimator(costs)
        est.estimate((0.5, 0.5, 0.0), goal)
        est.estimate((0.6, 0.5, 0.0), goal)                   # goal now the most-seen end
        backward = est.estimate(start, goal)
        self.assertEqual(backward[0], OK)
        self.assertAlmostEqual(backward[1], forward[1], delta=0.3)

    def test_goal_facing_away_from_a_close_wall_is_unreachable(self):
        """A forward-only car cannot arrive 0.45 m from a wall facing away from it: every
        arc it could arrive on starts inside the wall. Facing along or into the room is fine."""
        occ = np.zeros((80, 120), dtype=bool)
        occ[:, 0] = True                                      # wall along x = 0
        est = estimator(nav2_costs(occ))
        start = (3.0, 2.0, math.pi)
        self.assertEqual(est.estimate(start, (0.45, 2.0, 0.0))[0], UNREACHABLE)          # back to the wall
        self.assertEqual(est.estimate(start, (0.45, 2.0, math.pi / 2))[0], OK)           # along the wall
        self.assertEqual(est.estimate(start, (1.5, 2.0, 0.0))[0], OK)                    # room to turn in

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
