"""The stand-in world must follow the scoring sheet, and the car must move like the real one. ROS-free."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from navigation_sim.sim_core import (  # noqa: E402
    CarState, CloudModel, Vehicle, collides, generate_arena, in_view, occupancy, rect_distance, step_car,
    viewpoints, whole_car_in)

ZONES = {  # same layout as first_responder_navigation/config/arena_zones.yaml (Mapping's frame)
    "red": (0.0, 0.0, 0.76, 1.07),
    "blue": (5.62, 8.65, 6.38, 9.72),
    "green": (0.0, 8.65, 0.76, 9.72),
    "yellow": (5.62, 0.0, 6.38, 1.07),
}
START = (0.38, 0.535, 0.0)  # red zone centre, facing +x
CAR = Vehicle()


class TestArena(unittest.TestCase):
    def test_scoring_sheet_rules(self):
        for seed in range(20):
            a = generate_arena(ZONES, "red", seed=seed)
            self.assertTrue(3 <= len(a.obstacles) <= 5)
            self.assertEqual(len(a.standees), 12)
            for s in a.standees:
                for z in ZONES.values():
                    self.assertGreaterEqual(rect_distance(s, z), 1.0 - 1e-9)
            for i, g in enumerate(a.groups):          # groups (obstacle + leaning standees) 0.8 m apart
                for h in a.groups[i + 1:]:
                    self.assertGreaterEqual(min(rect_distance(r, q) for r in g for q in h), 0.8 - 1e-9)
            self.assertNotEqual(a.exit_colour, "red")
            self.assertFalse(collides(a, CAR, START), "start pose must be free")

    def test_occupancy_grid(self):
        a = generate_arena(ZONES, "red", seed=1)
        grid, ox, oy = occupancy(a, 0.05)
        cell = lambda x, y: grid[int((y - oy) / 0.05), int((x - ox) / 0.05)]  # noqa: E731
        self.assertEqual(cell(*START[:2]), 0)                                    # start is free
        cx, cy = (a.obstacles[0][0] + a.obstacles[0][2]) / 2, (a.obstacles[0][1] + a.obstacles[0][3]) / 2
        self.assertEqual(cell(cx, cy), 100)                                      # obstacle
        self.assertEqual(cell(a.court[0] - 0.4, 3.0), -1)                        # outside the walls: unknown
        self.assertEqual(cell(a.court[0] - 0.025, 3.0), 100)                     # wall

    def test_viewpoints_are_safe_and_outside_zones(self):
        a = generate_arena(ZONES, "red", seed=2)
        vps = viewpoints(a, CAR)
        self.assertGreaterEqual(len(vps), len(a.obstacles))
        for vp in vps:
            self.assertFalse(collides(a, CAR, vp))
            for z in ZONES.values():
                self.assertFalse(whole_car_in(z, CAR, vp))


class TestCar(unittest.TestCase):
    def drive(self, cmd_v, cmd_w, seconds, state=None, dt=0.01):
        s = state or CarState()
        for _ in range(int(seconds / dt)):
            s = step_car(s, CAR, cmd_v, cmd_w, dt)
        return s

    def test_accelerates_within_limit(self):
        s = self.drive(0.5, 0.0, 0.5)
        self.assertAlmostEqual(s.v, CAR.max_accel * 0.5, delta=0.01)
        self.assertAlmostEqual(self.drive(0.5, 0.0, 3.0).v, 0.5, delta=1e-6)

    def test_brakes_within_limit(self):
        s = self.drive(0.0, 0.0, 0.25, state=CarState(v=0.5))
        self.assertAlmostEqual(s.v, 0.5 - CAR.max_decel * 0.25, delta=0.01)

    def test_cannot_turn_tighter_than_minimum_radius(self):
        s = CarState(v=0.4)
        yaw0 = s.yaw
        s = self.drive(0.4, 5.0, 2.0, state=s)        # asks for a 0.08 m radius
        self.assertAlmostEqual(abs(s.yaw - yaw0), 0.4 * 2.0 / CAR.minimum_turning_radius, delta=0.01)

    def test_cannot_turn_on_the_spot(self):
        s = self.drive(0.0, 1.0, 2.0)
        self.assertEqual((s.x, s.y, s.yaw), (0.0, 0.0, 0.0))

    def test_whole_car_in_zone(self):
        self.assertTrue(whole_car_in(ZONES["red"], CAR, START))
        self.assertFalse(whole_car_in(ZONES["red"], CAR, (0.6, 0.535, 0.0)))  # nose sticks out


class TestSensing(unittest.TestCase):
    def test_camera_sees_only_ahead(self):
        a = generate_arena(ZONES, "red", seed=3)
        cloud = CloudModel(a)
        pose = (2.0, 3.0, 0.0)
        pts = cloud.points(pose)
        self.assertTrue(np.all(pts[:, 0] > 0))                     # forward only (blind behind)
        self.assertTrue(np.all(np.hypot(pts[:, 0], pts[:, 1]) <= 3.0 + 1e-6))
        self.assertTrue(in_view((0, 0, 0), (2.0, 0.5)))
        self.assertFalse(in_view((0, 0, 0), (-2.0, 0.0)))
        self.assertFalse(in_view((0, 0, math.pi / 2), (2.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
