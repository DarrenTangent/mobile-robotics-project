"""The last gate before the car. ROS-free."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from first_responder_navigation.gate import ZERO, Gate, GateSettings, pose_problem  # noqa: E402

GOOD = [0.0] * 36
GOOD[0] = GOOD[7] = 0.01 ** 2
GOOD[35] = 0.02 ** 2
BAD = list(GOOD)
BAD[0] = 0.5 ** 2
DRIVE = (0.5, 0.2)


def healthy_gate(**kw):
    g = Gate(GateSettings(**kw))
    g.on_pose(0.0, GOOD)
    g.on_cloud(0.0)
    return g


class TestGate(unittest.TestCase):
    def test_passes_commands_when_healthy(self):
        g = healthy_gate()
        self.assertEqual(g.on_cmd(0.1, DRIVE), DRIVE)
        self.assertIsNone(g.on_tick(0.15))

    def test_stops_before_first_pose(self):
        g = Gate(GateSettings())
        self.assertEqual(g.on_cmd(0.0, DRIVE), ZERO)
        self.assertEqual(g.on_tick(0.0), ZERO)

    def test_stops_on_uncertain_pose(self):
        g = healthy_gate()
        g.on_pose(0.2, BAD)
        self.assertEqual(g.on_cmd(0.25, DRIVE), ZERO)
        self.assertIn("xy std", g.problem(0.25))
        g.on_pose(0.3, GOOD)
        self.assertEqual(g.on_cmd(0.35, DRIVE), DRIVE)

    def test_stops_on_stale_pose(self):
        g = healthy_gate(pose_timeout=1.0, cloud_timeout=0)
        self.assertEqual(g.on_cmd(1.5, DRIVE), ZERO)
        self.assertIn("old", g.problem(1.5))

    def test_stops_on_stale_camera(self):
        g = healthy_gate(cloud_timeout=1.0)
        g.on_pose(1.4, GOOD)
        self.assertEqual(g.on_cmd(1.5, DRIVE), ZERO)
        self.assertIn("camera", g.problem(1.5))
        g.on_cloud(1.6)
        self.assertEqual(g.on_cmd(1.6, DRIVE), DRIVE)

    def test_camera_check_can_be_disabled(self):
        g = Gate(GateSettings(cloud_timeout=0))
        g.on_pose(0.0, GOOD)
        self.assertEqual(g.on_cmd(0.1, DRIVE), DRIVE)

    def test_zero_once_when_commands_stop_mid_drive(self):
        """The driver holds the last command: silence after moving must become a zero."""
        g = healthy_gate()
        g.on_cmd(0.1, DRIVE)
        g.on_pose(0.5, GOOD)
        g.on_cloud(0.5)
        self.assertIsNone(g.on_tick(0.4))          # still within cmd_timeout
        self.assertEqual(g.on_tick(0.7), ZERO)     # commands stopped
        self.assertIsNone(g.on_tick(0.8))          # zero already sent; stay quiet

    def test_quiet_when_idle(self):
        g = healthy_gate()
        g.on_cmd(0.1, ZERO)
        self.assertIsNone(g.on_tick(0.9))

    def test_pose_problem(self):
        self.assertIsNone(pose_problem(GOOD, 0.15, 0.2))
        self.assertEqual(pose_problem([float("nan")] * 36, 0.15, 0.2), "covariance malformed")
        self.assertEqual(pose_problem([0.0] * 5, 0.15, 0.2), "covariance malformed")


if __name__ == "__main__":
    unittest.main()
