"""plan_follow: deviation from the plan (ROS-free)."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from first_responder_navigation.plan_follow import FollowStats, distance_to_path  # noqa: E402


class TestPlanFollow(unittest.TestCase):
    def test_distance_to_path(self):
        path = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
        self.assertAlmostEqual(distance_to_path(path, 1.0, 0.3), 0.3)
        self.assertAlmostEqual(distance_to_path(path, 2.5, 1.0), 0.5)
        self.assertAlmostEqual(distance_to_path(path, -1.0, 0.0), 1.0)    # beyond the start
        self.assertEqual(distance_to_path([], 0.0, 0.0), math.inf)

    def test_first_and_current_plan(self):
        f = FollowStats()
        f.on_pose(5.0, 5.0)                        # before any plan: ignored
        f.on_plan([(0.0, 0.0), (4.0, 0.0)])
        f.on_pose(1.0, 0.05)
        f.on_plan([(1.0, 0.5), (4.0, 0.5)])        # replanned 0.5 m to the left
        f.on_pose(2.0, 0.5)
        s = f.summary()
        self.assertEqual(s["plans"], 2)
        self.assertEqual(s["poses"], 2)
        self.assertAlmostEqual(s["max_current"], 0.05)
        self.assertAlmostEqual(s["max_first"], 0.5)
        self.assertIn("2 plans", f.line())

    def test_no_data(self):
        self.assertIn("no plan", FollowStats().line())


if __name__ == "__main__":
    unittest.main()
