"""Integration checks: Mapping's map and viewpoints against Navigation and the zone file (no ROS)."""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
CFG = HERE.parents[2] / "first_responder_navigation" / "config"

from navigation_sim.integration_probe import check_contracts  # noqa: E402
from navigation_sim.map_world import court_of, rasterise, start_pose_in, zones_from_file  # noqa: E402
from navigation_sim.sim_core import generate_arena  # noqa: E402

COURT_ZONES = zones_from_file(CFG / "arena_zones.yaml")          # (0,0) = red corner
OLD_ZONES = zones_from_file(CFG / "arena_zones_red.yaml")        # (0,0) = red zone centre


def the_map(seed=1):
    truth = generate_arena(COURT_ZONES, "red", seed=seed)
    values, origin = rasterise(court_of(COURT_ZONES), truth.obstacles)
    return values, origin


def fails(lines):
    return [t for level, t in lines if level == "FAIL"]


class TestContracts(unittest.TestCase):
    def check(self, zones=COURT_ZONES, start="red", vps=((3.0, 4.0, 0.0),), map_pubs=("live_map",),
              vp_pubs=("viewpoints",), pose=None, frame="map"):
        values, origin = the_map()
        pose = pose or start_pose_in(COURT_ZONES, start)
        return check_contracts(values, 0.05, origin, frame, list(map_pubs), zones, start, list(vps), frame,
                               list(vp_pubs), pose)

    def test_good_setup_passes(self):
        self.assertEqual(fails(self.check()), [])

    def test_zone_file_in_another_frame_is_caught(self):
        # The old start-centred file on Mapping's court-frame map: zones on the walls.
        self.assertTrue(any("zone" in f for f in fails(self.check(zones=OLD_ZONES))), self.check(zones=OLD_ZONES))

    def test_simulator_map_instead_of_mappings_is_caught(self):
        self.assertTrue(fails(self.check(map_pubs=("sim_world",), vp_pubs=("sim_world",))))

    def test_viewpoint_in_a_zone_is_allowed(self):
        # Zones are passable (2026-12-10): a viewpoint on another zone is noted, not a failure.
        x0, y0, x1, y1 = COURT_ZONES["blue"]
        lines = self.check(vps=((3.0, 4.0, 0.0), ((x0 + x1) / 2, (y0 + y1) / 2, 0.0)))
        self.assertEqual(fails(lines), [])
        self.assertTrue(any(level == "NOTE" and "passable" in t for level, t in lines))

    def test_viewpoint_outside_court_and_wrong_start(self):
        self.assertTrue(fails(self.check(vps=((-1.0, 4.0, 0.0),))))
        self.assertTrue(fails(self.check(pose=(3.0, 4.0, 0.0))))     # not in the start zone

    def test_wrong_frame(self):
        self.assertTrue(fails(self.check(frame="odom")))


class TestOffline(unittest.TestCase):
    """Mapping's real viewpoint planner -> Navigation's real Cost Service core, on a test map."""

    def test_mapping_to_navigation(self):
        try:
            import scipy  # noqa: F401  (Mapping's planner needs it)
            from navigation_sim.offline_integration import run
        except ImportError as e:
            self.skipTest(f"needs scipy and the mapping package: {e}")
        values, origin = the_map(seed=1)
        lines, n = run(values, 0.05, origin, CFG / "arena_zones.yaml", "red")
        self.assertEqual(fails(lines), [], lines)
        self.assertGreater(n["viewpoints"], 0)
        self.assertGreater(n["reachable"], 0)        # at least one viewpoint drivable from the start


if __name__ == "__main__":
    unittest.main()
