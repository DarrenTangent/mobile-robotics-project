"""odom_localisation maths (ROS-free parts)."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from first_responder_navigation.odom_localisation_node import (
        base_from_camera, compose, covariance, empty_grid_size, grid_with_boxes, map_from_odom, parse_boxes)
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

    def test_first_odometry_lands_on_start(self):
        start, odom0 = (0.5, -0.2, 0.3), (2.0, 1.0, 1.2)
        tf = map_from_odom(start, odom0)
        for a, b in zip(compose(tf, odom0), start):
            self.assertAlmostEqual(a, b)
        moved = compose(tf, compose(odom0, (1.0, 0.0, 0.0)))   # 1 m ahead in the car's frame
        self.assertAlmostEqual(moved[0], 0.5 + math.cos(0.3))
        self.assertAlmostEqual(moved[1], -0.2 + math.sin(0.3))

    def test_camera_ahead_of_axle(self):
        # Camera 0.3 m ahead of base_link; car at (2, 1) facing +y: the axle is 0.3 m behind it in y.
        x, y, t = base_from_camera((2.0, 1.0, math.pi / 2), 0.3)
        self.assertAlmostEqual(x, 2.0)
        self.assertAlmostEqual(y, 0.7)
        self.assertAlmostEqual(t, math.pi / 2)
        self.assertEqual(base_from_camera((1.0, 2.0, 0.5), 0.0), (1.0, 2.0, 0.5))

    def test_covariance_passes_watchdog(self):
        self.assertIsNone(pose_problem(covariance(0.05, 0.05), 0.15, 0.20))

    def test_grid_size(self):
        self.assertEqual(empty_grid_size([-1.25, -6.15, 8.75, 1.25], 0.05), (200, 148))

    def test_boxes(self):
        self.assertEqual(parse_boxes("2.4,0.2,2.0,-0.2; "), [(2.0, -0.2, 2.4, 0.2)])
        self.assertEqual(parse_boxes(""), [])
        with self.assertRaises(ValueError):
            parse_boxes("1,2,3")

    def test_box_lands_in_grid(self):
        bounds, res = [0.0, 0.0, 2.0, 1.0], 0.1                 # 20 x 10 cells
        data = grid_with_boxes(bounds, res, [(1.0, 0.4, 1.2, 0.6)])
        cell = lambda x, y: data[int(y / res) * 20 + int(x / res)]   # noqa: E731
        self.assertEqual(cell(1.1, 0.5), 100)
        self.assertEqual(cell(0.9, 0.5), 0)
        self.assertEqual(cell(1.1, 0.7), 0)
        self.assertEqual(sum(v == 100 for v in data), 4)        # 2 x 2 cells


if __name__ == "__main__":
    unittest.main()
