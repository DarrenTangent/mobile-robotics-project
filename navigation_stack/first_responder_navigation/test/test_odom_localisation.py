"""odom_localisation maths (ROS-free parts)."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from first_responder_navigation.odom_localisation_node import compose, covariance, empty_grid_size
except ImportError as e:  # rclpy / tf2_ros missing off the robot
    raise unittest.SkipTest(f"ROS not available: {e}")

from first_responder_navigation.gate import pose_problem  # noqa: E402


class TestOdomLocalisation(unittest.TestCase):
    def test_compose_rotates_odometry_into_map(self):
        x, y, t = compose((1.0, 2.0, math.pi / 2), (1.0, 0.0, 0.0))
        self.assertAlmostEqual(x, 1.0)
        self.assertAlmostEqual(y, 3.0)
        self.assertAlmostEqual(t, math.pi / 2)

    def test_identity_start(self):
        self.assertEqual(compose((0.0, 0.0, 0.0), (0.4, -0.2, 0.3)), (0.4, -0.2, 0.3))

    def test_covariance_passes_watchdog(self):
        self.assertIsNone(pose_problem(covariance(0.05, 0.05), 0.15, 0.20))

    def test_grid_size(self):
        self.assertEqual(empty_grid_size([-1.25, -6.15, 8.75, 1.25], 0.05), (200, 148))


if __name__ == "__main__":
    unittest.main()
