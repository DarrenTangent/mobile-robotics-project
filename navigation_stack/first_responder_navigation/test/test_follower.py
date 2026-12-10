"""Route follower with reverse sections (Foxy). ROS-free, with a small kinematic car."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from first_responder_navigation.follower import (  # noqa: E402
    DONE, Follower, FollowerSettings, Grid, arc_blocked, footprint_samples, split_sections)

STEP = 0.05
FOOTPRINT = [0.285, 0.2, 0.285, -0.2, -0.115, -0.2, -0.115, 0.2]


def line(x0, y0, yaw, length, reverse=False):
    """Points along a straight line; the car faces yaw, and moves backwards if reverse."""
    sign = -1 if reverse else 1
    n = int(round(length / STEP))
    return [(x0 + sign * k * STEP * math.cos(yaw), y0 + sign * k * STEP * math.sin(yaw), yaw)
            for k in range(n + 1)]


def arc(x0, y0, yaw, radius, angle, reverse=False):
    """Points along a left arc of `radius` through `angle` rad (driven backwards if reverse)."""
    sign = -1 if reverse else 1
    n = int(round(radius * abs(angle) / STEP))
    pts = []
    for k in range(n + 1):
        s = sign * radius * abs(angle) * k / n
        th = yaw + s / radius
        pts.append((x0 + radius * (math.sin(th) - math.sin(yaw)), y0 - radius * (math.cos(th) - math.cos(yaw)), th))
    return pts


def drive(f: Follower, pose, seconds=40.0, dt=0.05, blocked=None):
    """Kinematic car: follows (v, w) exactly, curvature limited to the turning radius."""
    x, y, yaw = pose
    log = []
    t = 0.0
    while t < seconds:
        cmd = f.step(t, (x, y, yaw), blocked)
        log.append((t, cmd, (x, y, yaw)))
        if cmd.status:
            return cmd, log
        if abs(cmd.v) > 1e-9:
            k = max(-1 / 0.9, min(1 / 0.9, cmd.w / cmd.v))
            ds = cmd.v * dt
            mid = yaw + 0.5 * k * ds
            x, y, yaw = x + ds * math.cos(mid), y + ds * math.sin(mid), yaw + k * ds
        t += dt
    return None, log


class TestSections(unittest.TestCase):
    def test_forward_path_is_one_section(self):
        secs = split_sections(line(0, 0, 0, 2.0))
        self.assertEqual([s.reverse for s in secs], [False])

    def test_cusp_splits_forward_and_reverse(self):
        fwd = line(0, 0, 0, 1.5)
        back = line(1.5, 0, 0, 0.8, reverse=True)
        secs = split_sections(fwd + back[1:])
        self.assertEqual([s.reverse for s in secs], [False, True])
        self.assertAlmostEqual(secs[0].length, 1.5)
        self.assertAlmostEqual(secs[1].length, 0.8)
        self.assertEqual(secs[0].points[-1], secs[1].points[0])   # they share the cusp

    def test_reverse_arc(self):
        secs = split_sections(arc(0, 0, 0, 1.2, 0.6, reverse=True))
        self.assertEqual([s.reverse for s in secs], [True])


class TestFollowing(unittest.TestCase):
    def test_drives_forward_to_the_goal(self):
        f = Follower()
        f.set_path(line(0, 0, 0, 2.0), 0.0)
        cmd, log = drive(f, (0, 0, 0))
        self.assertEqual(cmd.status, DONE)
        self.assertTrue(all(c.v >= 0 for _, c, _ in log))

    def test_forward_cusp_then_reverse(self):
        f = Follower()
        path = line(0, 0, 0, 1.5) + line(1.5, 0, 0, 0.8, reverse=True)[1:]
        f.set_path(path, 0.0)
        cmd, log = drive(f, (0, 0, 0))
        self.assertEqual(cmd.status, DONE)
        speeds = [c.v for _, c, _ in log]
        first_back = next(i for i, v in enumerate(speeds) if v < 0)
        self.assertTrue(all(v >= 0 for v in speeds[:first_back]))
        stopped = 0
        for v in reversed(speeds[:first_back]):          # stopped just before reversing
            if v != 0:
                break
            stopped += 1
        self.assertGreaterEqual(stopped * 0.05, 0.5 - 1e-9)
        self.assertTrue(all(abs(v) <= 0.15 + 1e-9 for v in speeds[first_back:]))  # slow while blind
        x, y, _ = log[-1][2]
        self.assertLess(math.hypot(x - 0.7, y), 0.3)

    def test_follows_a_reverse_curve(self):
        f = Follower(FollowerSettings(xy_goal_tolerance=0.1))
        path = arc(0, 0, 0, 1.2, 0.7, reverse=True)
        f.set_path(path, 0.0)
        cmd, log = drive(f, (0, 0, 0))
        self.assertEqual(cmd.status, DONE)
        worst = max(min(math.dist(p[:2], q[:2]) for q in path) for _, _, p in log)
        self.assertLess(worst, 0.08)
        self.assertTrue(all(c.v <= 0 for _, c, _ in log))

    def test_refuses_long_blind_reversing(self):
        f = Follower(FollowerSettings(max_reverse_section=1.0))
        err = f.set_path(line(0, 0, 0, 1.5, reverse=True), 0.0)
        self.assertIn("no rear camera", err)

    def test_replan_that_flips_direction_mid_section_is_skipped(self):
        f = Follower()
        f.set_path(line(0, 0, 0, 3.0), 0.0)
        f.step(0.0, (0.5, 0, 0))
        flipped = line(0.5, 0, 0, 0.5, reverse=True) + line(0.0, 0, 0, 2.5)[1:]
        flipped[-1] = (3.0, 0.0, 0.0)
        self.assertIsNone(f.set_path(flipped, 0.1))
        self.assertGreater(f.step(0.1, (0.5, 0, 0)).v, 0)      # still driving forwards
        f.reset()
        f.set_path(flipped, 0.2)
        self.assertLess(f.step(0.2, (0.5, 0, 0)).v, 0)         # after the goal ended: taken

    def test_new_goal_is_taken_at_once(self):
        f = Follower()
        f.set_path(line(0, 0, 0, 3.0), 0.0)
        f.step(0.0, (0.5, 0, 0))
        f.set_path(line(0.5, 0, 0, 0.5, reverse=True), 0.1)    # different goal
        self.assertLess(f.step(0.1, (0.5, 0, 0)).v, 0)

    def test_u_shaped_section_start_is_not_a_cusp(self):
        f = Follower()
        u = line(0, 0, 0, 1.0) + arc(1.0, 0, 0, 1.0, math.pi)[1:]
        u += line(1.0, 2.0, math.pi, 1.0)[1:]
        back = line(u[-1][0], u[-1][1], math.pi, 0.5, reverse=True)[1:]
        f.set_path(u + back, 0.0)
        self.assertGreater(f.step(0.0, (0, 0, 0)).v, 0.1)

    def test_no_progress_fails(self):
        f = Follower(FollowerSettings(progress_time=2.0))
        f.set_path(line(0, 0, 0, 2.0), 0.0)
        for t in np.arange(0, 2.5, 0.05):
            cmd = f.step(float(t), (0, 0, 0))   # the car never moves
        self.assertIn("no progress", cmd.status)


class TestBlindCollisionCheck(unittest.TestCase):
    def grid(self, fill):
        return Grid(np.full((80, 80), fill, dtype=int), -2.0, -2.0, 0.05)

    def test_unknown_behind_blocks_reversing_only(self):
        g = self.grid(-1)
        outline = footprint_samples(FOOTPRINT)
        self.assertTrue(arc_blocked(g, (0, 0, 0), 0.0, 0.3, outline, reverse=True))
        self.assertFalse(arc_blocked(g, (0, 0, 0), 0.0, 0.3, outline, reverse=False))

    def test_lethal_ahead_blocks(self):
        g = self.grid(0)
        g.data[38:42, 47:49] = 100    # x 0.35-0.45 m ahead
        outline = footprint_samples(FOOTPRINT)
        self.assertTrue(arc_blocked(g, (0, 0, 0), 0.0, 0.3, outline, reverse=False))
        self.assertFalse(arc_blocked(g, (0, 0, 0), 0.0, 0.3, outline, reverse=True))

    def test_follower_stops_and_fails_on_collision(self):
        f = Follower()
        f.set_path(line(0, 0, 0, 0.8, reverse=True), 0.0)
        cmd = f.step(0.0, (0, 0, 0), blocked=lambda k, d, rev: rev)
        self.assertEqual((cmd.v, cmd.w), (0.0, 0.0))
        self.assertIn("behind", cmd.status)


if __name__ == "__main__":
    unittest.main()
