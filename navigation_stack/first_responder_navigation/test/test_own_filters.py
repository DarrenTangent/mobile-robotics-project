"""The watchdog's stand-ins for velocity_smoother and collision_monitor (Foxy). ROS-free."""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from first_responder_navigation.gate import (  # noqa: E402
    FLOAT32, ZERO, Gate, GateSettings, box_hits, cloud_xyz, count_in_box, points_in_polygon, quaternion_matrix,
    stop_reach)
from first_responder_navigation.params import build_params, derive, load_yaml  # noqa: E402

GOOD = [0.0] * 36
GOOD[0] = GOOD[7] = 0.01 ** 2
GOOD[35] = 0.02 ** 2
ROBOT = load_yaml(PKG / "config" / "robot.yaml")
BOX = derive(ROBOT)["stop_polygon"]


def gate(**kw):
    g = Gate(GateSettings(**kw))
    g.on_pose(0.0, GOOD)
    g.on_cloud(0.0)
    return g


def keep_fresh(g, t):
    g.on_pose(t, GOOD)
    g.on_cloud(t)


class TestSmoothing(unittest.TestCase):
    S = dict(max_velocity=0.5, max_accel=0.5, max_decel=1.0)

    def drive(self, g, cmd, t0, seconds, rate=20.0):
        out, t = None, t0
        while t < t0 + seconds - 1e-9:
            t += 1 / rate
            keep_fresh(g, t)
            out = g.on_cmd(t, cmd)
        return out, t

    def test_off_by_default(self):
        g = gate()
        self.assertEqual(g.on_cmd(0.1, (0.5, 0.2)), (0.5, 0.2))

    def test_ramps_up_at_max_accel(self):
        g = gate(**self.S)
        (v, _), _ = self.drive(g, (0.5, 0.0), 0.0, 0.5)
        self.assertAlmostEqual(v, 0.25 - 0.025, places=6)  # first step has dt 0, then 0.5 m/s^2

    def test_caps_speed(self):
        g = gate(**self.S)
        (v, _), _ = self.drive(g, (2.0, 0.0), 0.0, 3.0)
        self.assertAlmostEqual(v, 0.5)

    def test_brakes_at_max_decel(self):
        g = gate(**self.S)
        _, t = self.drive(g, (0.5, 0.0), 0.0, 2.0)
        (v, _), _ = self.drive(g, (0.0, 0.0), t, 0.2)
        self.assertAlmostEqual(v, 0.5 - 0.2 * 1.0, places=6)

    def test_keeps_curvature_while_ramping(self):
        g = gate(**self.S)
        (v, w), _ = self.drive(g, (0.5, 0.25), 0.0, 0.4)  # curvature 0.5 1/m
        self.assertLess(v, 0.5)
        self.assertAlmostEqual(w / v, 0.5)

    def test_ticks_keep_ramping_between_commands(self):
        g = gate(**self.S)
        _, t = self.drive(g, (0.5, 0.0), 0.0, 2.0)
        keep_fresh(g, t + 0.05)
        g.on_cmd(t + 0.05, ZERO)  # the controller's last command on reaching the goal
        outs = []
        for k in range(2, 6):
            keep_fresh(g, t + 0.05 * k)
            outs.append(g.on_tick(t + 0.05 * k))
        speeds = [o[0] for o in outs]
        self.assertTrue(all(a > b for a, b in zip(speeds, speeds[1:])), speeds)

    def test_safety_stop_is_not_ramped(self):
        g = gate(**self.S)
        _, t = self.drive(g, (0.5, 0.0), 0.0, 2.0)
        g.on_pose(t + 0.05, [0.5 ** 2] * 36)  # localisation lost
        self.assertEqual(g.on_cmd(t + 0.05, (0.5, 0.0)), ZERO)

    def test_restart_ramps_from_zero(self):
        g = gate(**self.S)
        keep_fresh(g, 10.0)
        g.on_cmd(10.0, (0.5, 0.0))
        v, _ = g.on_cmd(10.05, (0.5, 0.0))
        self.assertLessEqual(v, 0.5 * 0.1 + 1e-9)


class TestStopBox(unittest.TestCase):
    def test_polygon(self):
        square = [0, 0, 1, 0, 1, 1, 0, 1]
        pts = np.array([[0.5, 0.5], [1.5, 0.5], [-0.1, 0.5], [0.5, 0.99]])
        self.assertEqual(points_in_polygon(pts, square).tolist(), [True, False, False, True])

    def test_counts_only_points_in_box_and_height(self):
        s = GateSettings(stop_box=BOX)
        front = BOX[0]
        pts = np.array([
            [front - 0.05, 0.0, 0.2],   # in the box
            [front - 0.05, 0.0, 0.01],  # floor
            [front - 0.05, 0.0, 2.0],   # too high
            [front + 0.20, 0.0, 0.2],   # past the box
            [0.3, 0.0, np.nan],         # invalid ZED point
        ])
        self.assertEqual(count_in_box(pts, s), 1)

    def test_stops_with_more_than_max_points(self):
        g = gate(stop_box=BOX, stop_max_points=3)
        g.on_cloud(0.1, 3)
        self.assertEqual(g.on_cmd(0.1, (0.3, 0.0)), (0.3, 0.0))
        g.on_cloud(0.2, 4)
        self.assertEqual(g.on_cmd(0.2, (0.3, 0.0)), ZERO)
        self.assertIn("stop box", g.problem(0.2))
        g.on_cloud(0.3, 0)
        self.assertEqual(g.on_cmd(0.3, (0.3, 0.0)), (0.3, 0.0))

    def test_reversing_allowed_with_obstacle_ahead(self):
        g = gate(stop_box=BOX, stop_max_points=3)
        g.on_cloud(0.1, 50)
        self.assertEqual(g.on_cmd(0.1, (0.2, 0.0)), ZERO)          # forward blocked
        self.assertEqual(g.on_cmd(0.2, (-0.05, 0.0)), (-0.05, 0.0))  # BackUp passes
        self.assertIsNone(g.on_tick(0.25))                          # tick does not cancel it

    def test_reversing_with_smoothing_ramps_backwards(self):
        g = gate(stop_box=BOX, max_accel=0.5, max_decel=1.0, max_velocity=0.5)
        t = 0.0
        for _ in range(10):
            t += 0.05
            keep_fresh(g, t)
            g.on_cloud(t, 50)
            v, _ = g.on_cmd(t, (-0.05, 0.0))
        self.assertAlmostEqual(v, -0.05)

    def test_health_problems_still_stop_reversing(self):
        g = gate(stop_box=BOX)
        g.on_pose(0.1, [0.5 ** 2] * 36)
        self.assertEqual(g.on_cmd(0.1, (-0.05, 0.0)), ZERO)

    def dyn_gate(self):
        d = derive(ROBOT)
        return gate(stop_box=BOX, stop_max_points=3, stop_bumper_x=d["stop_bumper_x"], stop_latency=0.2,
                    stop_decel=0.8, stop_margin=0.05, stop_min_extension=0.10), d["stop_bumper_x"]

    def test_reach_grows_with_speed(self):
        s = GateSettings(stop_latency=0.2, stop_decel=0.8, stop_margin=0.05, stop_min_extension=0.10)
        self.assertAlmostEqual(stop_reach(0.0, s), 0.10)
        self.assertAlmostEqual(stop_reach(0.5, s), 0.5 * 0.2 + 0.25 / 1.6 + 0.05)
        self.assertLess(stop_reach(0.15, s), stop_reach(0.5, s))

    def test_slow_car_may_turn_away_from_close_obstacle(self):
        g, bumper = self.dyn_gate()
        g.on_cloud(0.1, 10, np.full(10, bumper + 0.20))   # 20 cm ahead of the bumper
        self.assertEqual(g.on_cmd(0.1, (0.15, 0.1)), (0.15, 0.1))  # crawling: reach 0.10-0.13 m
        self.assertEqual(g.on_cmd(0.2, (0.5, 0.0)), ZERO)          # full speed: reach ~0.31 m

    def test_close_obstacle_always_stops(self):
        g, bumper = self.dyn_gate()
        g.on_cloud(0.1, 10, np.full(10, bumper + 0.05))
        self.assertEqual(g.on_cmd(0.1, (0.15, 0.0)), ZERO)
        self.assertEqual(g.on_cmd(0.2, (-0.15, 0.0)), (-0.15, 0.0))  # reversing still allowed

    def test_box_hits_returns_x(self):
        s = GateSettings(stop_box=BOX)
        pts = np.array([[BOX[0] - 0.05, 0.0, 0.2], [BOX[0] + 0.2, 0.0, 0.2]])
        np.testing.assert_allclose(box_hits(pts, s), [BOX[0] - 0.05])

    def test_off_ignores_counts(self):
        g = gate()
        g.on_cloud(0.1, 1000)
        self.assertIsNone(g.problem(0.1))


class TestCloudParsing(unittest.TestCase):
    def cloud(self, points, extra_bytes=4, row_padding=0, width=None):
        n = len(points)
        width = width or n
        step = 12 + extra_bytes
        rows = []
        for r in range(n // width):
            row = b"".join(np.array(p, "<f4").tobytes() + b"\0" * extra_bytes
                           for p in points[r * width:(r + 1) * width])
            rows.append(row + b"\0" * row_padding)
        field = lambda name, off: SimpleNamespace(name=name, offset=off, datatype=FLOAT32)  # noqa: E731
        return SimpleNamespace(fields=[field("x", 0), field("y", 4), field("z", 8)], is_bigendian=False,
                               point_step=step, height=n // width, width=width,
                               row_step=width * step + row_padding, data=b"".join(rows))

    def test_reads_xyz(self):
        pts = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
        np.testing.assert_allclose(cloud_xyz(self.cloud(pts), 1), pts)
        np.testing.assert_allclose(cloud_xyz(self.cloud(pts), 2), pts[::2])

    def test_organised_cloud_with_row_padding(self):
        pts = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
        np.testing.assert_allclose(cloud_xyz(self.cloud(pts, row_padding=8, width=2), 1), pts)

    def test_quaternion(self):
        yaw = math.pi / 2
        q = SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
        np.testing.assert_allclose(quaternion_matrix(q) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


class TestFoxySwitch(unittest.TestCase):
    def build(self, own):
        return build_params(load_yaml(PKG / "config" / "nav2_params.yaml"), ROBOT,
                            load_yaml(PKG / "config" / "arena_zones.yaml"),
                            bt_xml=str(PKG / "behavior_trees" / "navigate_no_spin.xml"), own_filters=own)[0]

    def test_humble_default(self):
        p = self.build(False)
        w = p["localisation_watchdog"]["ros__parameters"]
        self.assertEqual((w["smooth"], w["stop_box_enabled"], w["cmd_in_topic"]), (False, False, "cmd_vel_safe"))
        self.assertIn("collision_monitor", p["lifecycle_manager_navigation"]["ros__parameters"]["node_names"])

    def test_own_filters(self):
        p = self.build(True)
        w = p["localisation_watchdog"]["ros__parameters"]
        self.assertEqual((w["smooth"], w["stop_box_enabled"], w["cmd_in_topic"]), (True, True, "cmd_vel_nav"))
        self.assertEqual(w["stop_box"], p["collision_monitor"]["ros__parameters"]["PolygonStop"]["points"])
        self.assertIsInstance(w["max_accel"], float)
        names = p["lifecycle_manager_navigation"]["ros__parameters"]["node_names"]
        self.assertNotIn("collision_monitor", names)
        self.assertNotIn("velocity_smoother", names)


if __name__ == "__main__":
    unittest.main()
