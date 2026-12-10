"""Tests for the Hybrid-A* prototype. Run from the hybrid_astar folder:

    python -m unittest discover -s tests -v

Each test maps to a requirement in CLAUDE.md.
"""

import math
import random
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dubins  # noqa: E402
from arena import generate_arena, rect_distance  # noqa: E402
from collision import FootprintChecker, footprint_polygon  # noqa: E402
from config import MAX_PADDED_HALF_WIDTH, load_config, validate  # noqa: E402
from costmap import LETHAL, Costmap  # noqa: E402
from planner import HybridAStar  # noqa: E402

# Wall-clock limits make results depend on machine load, so tests rely on the iteration cap instead.
_LOADED = load_config()
CFG = replace(_LOADED, planner=replace(_LOADED.planner, max_planning_time=120.0))
RES = CFG.costmap.resolution


def empty_costmap(w=4.0, h=4.0, cfg=CFG):
    occ = np.zeros((int(h / RES), int(w / RES)), dtype=np.int8)
    return Costmap.from_occupancy(occ, RES, (0.0, 0.0), cfg.costmap, cfg.vehicle.padded_half_width)


def arena_costmap(seed, exit_zone=None):
    arena = generate_arena(CFG.arena, RES, seed=seed)
    base = Costmap.from_occupancy(arena.occupancy, RES, arena.origin, CFG.costmap,
                                  CFG.vehicle.padded_half_width)
    return arena, base, base.with_keepout(arena.keepout_rects(exit_zone))


def assert_path_valid(tc, poses, costmap, cfg=CFG):
    """The properties every returned path must have."""
    checker = FootprintChecker(costmap, cfg.vehicle)
    rho = cfg.vehicle.minimum_turning_radius
    for p in poses:
        tc.assertTrue(checker.is_free(p), f"footprint collides at {p}")
    for a, b in zip(poses[:-1], poses[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        ds = math.hypot(dx, dy)
        if ds < 1e-9:
            continue
        # Forward only: each step moves along the current heading, never backwards.
        tc.assertGreater(dx * math.cos(a[2]) + dy * math.sin(a[2]), 0, "path reverses")
        # Turning radius: heading change per metre never exceeds 1 / R.
        dth = abs(math.remainder(b[2] - a[2], 2 * math.pi))
        tc.assertLessEqual(dth / ds, 1 / rho * 1.02, "turns tighter than minimum_turning_radius")


class TestDubins(unittest.TestCase):
    def test_every_word_reaches_goal(self):
        rng = random.Random(0)
        for _ in range(500):
            s = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-4, 4))
            g = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-4, 4))
            rho = rng.uniform(0.3, 2.0)
            for path in dubins.all_paths(s, g, rho):
                x, y, th = path.pose_at(path.length)
                self.assertAlmostEqual(x, g[0], places=6)
                self.assertAlmostEqual(y, g[1], places=6)
                self.assertAlmostEqual(math.remainder(th - g[2], 2 * math.pi), 0, places=6)

    def test_shortest_at_least_straight_line(self):
        rng = random.Random(1)
        for _ in range(200):
            s = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-4, 4))
            g = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-4, 4))
            self.assertGreaterEqual(dubins.shortest_length(s, g, 0.9) + 1e-9,
                                    math.hypot(g[0] - s[0], g[1] - s[1]))

    def test_straight_ahead_is_straight(self):
        self.assertAlmostEqual(dubins.shortest_length((0, 0, 0), (2, 0, 0), 0.9), 2.0, places=9)


class TestConfig(unittest.TestCase):
    def test_default_config_is_valid(self):
        validate(CFG)

    def test_padded_half_width_limit_is_enforced(self):
        too_wide = replace(CFG, vehicle=replace(CFG.vehicle, width=2 * MAX_PADDED_HALF_WIDTH), warnings=[])
        with self.assertRaises(ValueError):
            validate(too_wide)

    def test_reverse_motion_model_rejected(self):
        bad = replace(CFG, planner=replace(CFG.planner, motion_model_for_search="REEDS_SHEPP"), warnings=[])
        with self.assertRaises(ValueError):
            validate(bad)


class TestPlanner(unittest.TestCase):
    def test_empty_map_plan_is_valid(self):
        cm = empty_costmap()
        res = HybridAStar(cm, CFG).plan((1.0, 1.0, 0.0), (3.0, 3.0, math.pi / 2))
        self.assertTrue(res.success, res.reason)
        assert_path_valid(self, res.poses, cm)
        np.testing.assert_allclose(res.poses[-1][:2], (3.0, 3.0), atol=CFG.planner.goal_xy_tolerance)

    def test_goal_behind_needs_a_loop_not_a_spin(self):
        cm = empty_costmap(6, 6)
        res = HybridAStar(cm, CFG).plan((3.0, 3.0, 0.0), (2.5, 3.0, 0.0))
        self.assertTrue(res.success, res.reason)
        assert_path_valid(self, res.poses, cm)
        self.assertGreater(res.length, 2 * math.pi * CFG.vehicle.minimum_turning_radius * 0.5)

    def test_enclosed_goal_fails_cleanly(self):
        occ = np.zeros((80, 80), dtype=np.int8)
        occ[40:60, 40] = occ[40:60, 60] = occ[40, 40:61] = occ[60, 40:61] = 100  # closed box
        cm = Costmap.from_occupancy(occ, RES, (0, 0), CFG.costmap, CFG.vehicle.padded_half_width)
        res = HybridAStar(cm, CFG).plan((0.5, 0.5, 0.0), (2.5, 2.5, 0.0))
        self.assertFalse(res.success)

    def test_goal_in_obstacle_rejected(self):
        occ = np.zeros((80, 80), dtype=np.int8)
        occ[50:56, 50:56] = 100
        cm = Costmap.from_occupancy(occ, RES, (0, 0), CFG.costmap, CFG.vehicle.padded_half_width)
        res = HybridAStar(cm, CFG).plan((0.5, 0.5, 0.0), (2.65, 2.65, 0.0))
        self.assertFalse(res.success)
        self.assertIn("goal", res.reason)

    def test_unknown_space_is_not_free(self):
        occ = np.zeros((80, 120), dtype=np.int8)
        occ[:, 55:65] = -1  # unknown band cuts the map in two
        cm = Costmap.from_occupancy(occ, RES, (0, 0), CFG.costmap, CFG.vehicle.padded_half_width)
        res = HybridAStar(cm, CFG).plan((1.0, 2.0, 0.0), (5.0, 2.0, 0.0))
        self.assertFalse(res.success)


class TestArenas(unittest.TestCase):
    SEEDS = range(8)

    def test_arena_rules(self):
        a = CFG.arena
        for seed in self.SEEDS:
            arena = generate_arena(a, RES, seed=seed)
            self.assertTrue(a.num_obstacles[0] <= len(arena.obstacles) <= a.num_obstacles[1])
            self.assertEqual(len(arena.standees), a.num_standees)
            for i, o1 in enumerate(arena.obstacles):
                for o2 in arena.obstacles[i + 1:]:
                    self.assertGreaterEqual(rect_distance(o1, o2), a.obstacle_clearance - 1e-9)
            for s in arena.standees:
                for z in arena.zones.values():
                    self.assertGreaterEqual(rect_distance(s, z), a.standee_zone_clearance - 1e-9)

    def test_exit_plans_valid_and_whole_car_in_zone(self):
        for seed in self.SEEDS:
            arena, _, _ = arena_costmap(seed)
            for exit_zone in arena.other_zones():
                with self.subTest(seed=seed, exit=exit_zone):
                    cm = arena_costmap(seed, exit_zone)[2]
                    res = HybridAStar(cm, CFG).plan(arena.start_pose(), arena.zone_goal_pose(exit_zone))
                    self.assertTrue(res.success, res.reason)
                    assert_path_valid(self, res.poses, cm)
                    # Never touches a keep-out zone (they are LETHAL, so assert_path_valid covers
                    # it; check explicitly anyway).
                    checker = FootprintChecker(cm, CFG.vehicle)
                    self.assertTrue(checker.path_is_free(res.poses))
                    # Whole unpadded footprint inside the exit zone at the end.
                    x0, y0, x1, y1 = arena.zones[exit_zone]
                    poly = footprint_polygon(CFG.vehicle, res.poses[-1], padded=False)
                    self.assertTrue(np.all((poly[:, 0] > x0) & (poly[:, 0] < x1)
                                           & (poly[:, 1] > y0) & (poly[:, 1] < y1)))

    def test_keepout_blocks_unchosen_zones(self):
        arena, _, cm = arena_costmap(0, exit_zone=None)
        for name in arena.other_zones():
            x, y = arena.zone_center(name)
            ix, iy = cm.world_to_cell(x, y)
            self.assertEqual(cm.data[iy, ix], LETHAL, f"{name} should be keep-out before the exit is known")
        res = HybridAStar(cm, CFG).plan(arena.start_pose(), arena.zone_goal_pose(arena.other_zones()[0]))
        self.assertFalse(res.success)


if __name__ == "__main__":
    unittest.main()
