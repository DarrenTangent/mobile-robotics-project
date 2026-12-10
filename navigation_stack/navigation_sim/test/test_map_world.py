"""The integration test's world from a Mapping prior map (ROS-free)."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
REPO = HERE.parents[3]

from navigation_sim.map_world import (  # noqa: E402
    FREE, OCCUPIED, UNKNOWN, arena_from_map, court_of, load_map_yaml, obstacles_from_grid, rasterise,
    start_pose_in, write_map, zones_from_file)
from navigation_sim.sim_core import Vehicle, collides, generate_arena, rect_distance  # noqa: E402

ZONES_FILE = REPO / "navigation_stack" / "first_responder_navigation" / "config" / "arena_zones_court.yaml"


def court_zones():
    return zones_from_file(ZONES_FILE)


class TestMapFiles(unittest.TestCase):
    def test_round_trip(self):
        zones = court_zones()
        values, origin = rasterise(court_of(zones), [(2.0, 3.0, 2.5, 3.4)], unknown=[(0.1, 4.0, 0.4, 5.0)])
        with tempfile.TemporaryDirectory() as d:
            values2, res, origin2 = load_map_yaml(write_map(values, 0.05, origin, d))
        self.assertEqual(res, 0.05)
        self.assertEqual(origin2, origin)
        # Same thresholds as Mapping's files (free_thresh 0.25): nav2's map_server reads the
        # unknown grey (205, i.e. 0.196) as FREE. Everything else survives unchanged.
        expected = values.copy()
        expected[values == UNKNOWN] = FREE
        np.testing.assert_array_equal(values2, expected)
        self.assertEqual(set(np.unique(values)), {FREE, OCCUPIED, UNKNOWN})

    def test_reads_mappings_own_writer(self):
        try:
            sys.path.insert(0, str(REPO / "mapping_package"))
            from mapping_package.prior_map import PriorMap, save_prior_map
        except Exception as e:  # mapping's imports missing on this machine
            self.skipTest(f"mapping_package not importable: {e}")
        values = np.zeros((40, 60), dtype=np.int8)
        values[:, :3] = 100
        values[10:15, 20:30] = 100
        values[30:, 50:] = -1
        with tempfile.TemporaryDirectory() as d:
            path = save_prior_map(PriorMap(values=values, resolution_m=0.05, origin_xy=(-0.5, -0.5)), d)
            got, res, origin = load_map_yaml(path)
        # KNOWN MAPPING ISSUE: free_thresh 0.25 makes map_server read unknown (205) as free;
        # map_saver's 0.196 would keep it unknown. This test pins what navigation receives.
        expected = values.copy()
        expected[values == -1] = 0
        np.testing.assert_array_equal(got, expected)
        self.assertEqual((res, origin), (0.05, (-0.5, -0.5)))


class TestWorld(unittest.TestCase):
    def test_obstacles_recovered(self):
        zones = court_zones()
        boxes = [(2.0, 3.0, 2.5, 3.4), (4.0, 6.0, 4.4, 6.6)]
        values, origin = rasterise(court_of(zones), boxes)
        found = obstacles_from_grid(values, 0.05, origin, court_of(zones))
        self.assertEqual(len(found), 2)                       # the walls are not obstacles
        for b in boxes:
            self.assertTrue(any(all(abs(u - v) <= 0.051 for u, v in zip(b, f)) for f in found), (b, found))

    def test_arena_on_a_simulated_map(self):
        zones, car = court_zones(), Vehicle()
        for seed in range(5):
            truth = generate_arena(zones, "red", seed=seed)
            values, origin = rasterise(truth.court, truth.obstacles, unknown=[(0.0, 2.0, 0.35, 7.0)])
            for start in ("red", "yellow", "green", "blue"):
                a = arena_from_map(values, 0.05, origin, zones, start, seed=seed)
                self.assertEqual(a.court, court_of(zones))
                self.assertEqual(len(a.obstacles), len(truth.obstacles))
                self.assertGreaterEqual(len(a.standees), 4)
                self.assertNotEqual(a.exit_colour, start)
                for s in a.standees:
                    self.assertTrue(all(rect_distance(s, z) >= 0.5 for z in zones.values()))
                    self.assertTrue(a.in_court(np.array([[(s[0] + s[2]) / 2, (s[1] + s[3]) / 2]]))[0])
                self.assertFalse(collides(a, car, start_pose_in(zones, start)), f"seed {seed} start {start}")

    def test_start_pose_faces_court(self):
        zones = court_zones()
        x, y, yaw = start_pose_in(zones, "red")
        self.assertEqual((x, y), (0.38, 0.535))          # centre of the real red sheet (0.76 x 1.07)
        self.assertGreater(math.cos(yaw), 0)
        self.assertGreater(math.sin(yaw), 0)


if __name__ == "__main__":
    unittest.main()
