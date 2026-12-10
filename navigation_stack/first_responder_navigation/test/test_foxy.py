"""The Foxy (Nav2 0.4.7) parameter set, behaviour tree and keep-out layer. ROS-free."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from first_responder_navigation.params import (  # noqa: E402
    HUMBLE_ONLY, ParamError, bt_with_follower, build_params, check_bt_xml, load_yaml)
from first_responder_navigation.zones import KEEPOUT, bounds_from_params, keepout_mask_on_grid  # noqa: E402

NAV2 = load_yaml(PKG / "config" / "nav2_params.yaml")
FOXY = load_yaml(PKG / "config" / "nav2_params_foxy.yaml")
ROBOT = load_yaml(PKG / "config" / "robot.yaml")
ZONES = load_yaml(PKG / "config" / "arena_zones.yaml")
BT_FOXY = PKG / "behavior_trees" / "navigate_no_spin_foxy.xml"
BT_HUMBLE = PKG / "behavior_trees" / "navigate_no_spin.xml"


def build(foxy=None, robot=None, **kw):
    return build_params(NAV2, robot or ROBOT, ZONES, bt_xml=str(BT_FOXY), distro="foxy", nav2_foxy=foxy or FOXY,
                        **kw)


def forward_only():
    robot = copy.deepcopy(ROBOT)
    robot["reversing"]["planned"] = False
    return robot


def _walk(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        yield obj
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


class TestFoxyParams(unittest.TestCase):
    def test_builds_and_resolves(self):
        params, _ = build()
        self.assertFalse([v for v in _walk(params) if isinstance(v, str) and "${" in v])

    def test_no_empty_lists(self):
        # Foxy's rcl YAML parser rejects empty arrays.
        params, _ = build()
        self.assertFalse([v for v in _walk(params) if isinstance(v, list) and not v])

    def test_humble_only_sections_gone(self):
        params, _ = build()
        for name in HUMBLE_ONLY:
            self.assertNotIn(name, params)
        self.assertIn("recoveries_server", params)

    def test_foxy_server_names(self):
        params, _ = build()
        self.assertEqual(params["planner_server"]["ros__parameters"]["GridBased"]["plugin"],
                         "smac_planner/SmacPlanner")
        self.assertEqual(params["lifecycle_manager_navigation"]["ros__parameters"]["node_names"],
                         ["controller_server", "planner_server", "recoveries_server", "bt_navigator"])
        rec = params["recoveries_server"]["ros__parameters"]
        self.assertIn("back_up", rec["recovery_plugins"])  # the Foxy BT calls the "back_up" action
        ctrl = params["controller_server"]["ros__parameters"]
        self.assertIn(ctrl["goal_checker_plugin"], ctrl)

    def test_watchdog_replaces_smoother_and_monitor(self):
        params, _ = build()
        w = params["localisation_watchdog"]["ros__parameters"]
        self.assertEqual((w["smooth"], w["stop_box_enabled"], w["cmd_in_topic"]), (True, True, "cmd_vel_nav"))

    def test_keepout_layer_matches_map(self):
        params, _ = build(namespace="robot")
        g = params["global_costmap"]["global_costmap"]["ros__parameters"]
        self.assertEqual(g["plugins"], ["static_layer", "keepout_layer", "inflation_layer"])
        self.assertTrue(g["use_maximum"])
        self.assertEqual(g["keepout_layer"]["map_topic"], "/robot/keepout_filter_mask")
        k = params["keepout_mask"]["ros__parameters"]
        self.assertEqual((k["match_map_topic"], k["free_value"]), (ROBOT["topics"]["map"], -1))

    def test_rules_still_enforced(self):
        bad = copy.deepcopy(FOXY)
        bad["planner_server"]["ros__parameters"]["GridBased"]["motion_model_for_search"] = "REEDS_SHEPP"
        with self.assertRaises(ParamError):
            build(foxy=bad, robot=forward_only())   # reverse planning without the follower
        robot = copy.deepcopy(ROBOT)
        robot["reversing"]["penalty"] = 1.0
        with self.assertRaises(ParamError):
            build(robot=robot)                       # reversing must cost more than driving forwards
        bad = copy.deepcopy(FOXY)
        bad["recoveries_server"]["ros__parameters"]["recovery_plugins"] = ["spin", "back_up"]
        bad["recoveries_server"]["ros__parameters"]["spin"] = {"plugin": "nav2_recoveries/Spin"}
        with self.assertRaises(ParamError):
            build(foxy=bad)

    def test_shared_values_match_humble(self):
        humble, _ = build_params(NAV2, ROBOT, ZONES, bt_xml=str(BT_HUMBLE))
        foxy, _ = build()
        for path in ("controller_server.ros__parameters.FollowPath.desired_linear_vel",
                     "controller_server.ros__parameters.FollowPath.inflation_cost_scaling_factor",
                     "controller_server.ros__parameters.general_goal_checker.xy_goal_tolerance",
                     "planner_server.ros__parameters.GridBased.minimum_turning_radius",
                     "global_costmap.global_costmap.ros__parameters.footprint"):
            a, b = humble, foxy
            for part in path.split("."):
                a, b = a[part], b[part]
            self.assertEqual(a, b, path)
        self.assertEqual(foxy["cost_service"], humble["cost_service"])

    def test_foxy_needs_its_file(self):
        with self.assertRaises(ParamError):
            build_params(NAV2, ROBOT, ZONES, distro="foxy")


class TestBackUpDirection(unittest.TestCase):
    def test_shipped_trees(self):
        check_bt_xml(BT_FOXY, ROBOT, "foxy")
        check_bt_xml(BT_HUMBLE, ROBOT, "humble")

    def test_backup_too_long_rejected(self):
        robot = copy.deepcopy(ROBOT)
        robot["speeds"]["max_backup_distance"] = 0.2
        with self.assertRaises(ParamError):
            check_bt_xml(BT_FOXY, robot, "foxy")

    def test_local_costmap_sees_map_behind(self):
        for params in (build()[0], build_params(NAV2, ROBOT, ZONES, bt_xml=str(BT_HUMBLE))[0]):
            lcm = params["local_costmap"]["local_costmap"]["ros__parameters"]
            self.assertEqual(lcm["plugins"][0], "static_layer")
            self.assertEqual(lcm["static_layer"]["map_topic"], ROBOT["topics"]["map"])

    def test_forward_only_when_reversing_is_off(self):
        params, _ = build(robot=forward_only())
        self.assertEqual(params["planner_server"]["ros__parameters"]["GridBased"]["motion_model_for_search"], "DUBIN")
        self.assertNotIn("path_follower", params)
        self.assertEqual(params["localisation_watchdog"]["ros__parameters"]["max_reverse_distance"],
                         ROBOT["speeds"]["max_backup_distance"] + 0.1)

    def test_planned_reversing(self):
        params, _ = build()
        smac = params["planner_server"]["ros__parameters"]["GridBased"]
        self.assertEqual((smac["motion_model_for_search"], smac["smooth_path"], smac["reverse_penalty"]),
                         ("REEDS_SHEPP", False, float(ROBOT["reversing"]["penalty"])))
        f = params["path_follower"]["ros__parameters"]
        rpp = params["controller_server"]["ros__parameters"]["FollowPath"]
        self.assertEqual(f["lookahead"], rpp["lookahead_dist"])
        self.assertEqual(f["reverse_speed"], ROBOT["speeds"]["backup_speed"])
        self.assertEqual(f["max_reverse_section"], ROBOT["reversing"]["max_section"])
        self.assertTrue(all(isinstance(v, (float, str)) for v in f.values() if not isinstance(v, bool)))
        w = params["localisation_watchdog"]["ros__parameters"]
        self.assertGreater(w["max_reverse_distance"], f["max_reverse_section"])  # watchdog is the backstop

    def test_humble_stays_forward_only(self):
        params, warnings = build_params(NAV2, ROBOT, ZONES, bt_xml=str(BT_HUMBLE))
        self.assertEqual(params["planner_server"]["ros__parameters"]["GridBased"]["motion_model_for_search"], "DUBIN")
        self.assertNotIn("path_follower", params)
        self.assertTrue(any("Foxy-only" in w for w in warnings))

    def test_tree_sends_followpath_to_the_follower(self):
        xml = bt_with_follower(BT_FOXY.read_text())
        self.assertIn('<FollowPath server_name="follow_path_reversing" path="{path}"', xml)
        self.assertEqual(bt_with_follower(xml), xml)   # applied once only
        with self.assertRaises(ParamError):
            bt_with_follower("<root/>")

    def test_wrong_sign_rejected(self):
        with self.assertRaises(ParamError):
            check_bt_xml(BT_HUMBLE, ROBOT, "foxy")  # +0.15 drives FORWARDS on Foxy
        with self.assertRaises(ParamError):
            check_bt_xml(BT_FOXY, ROBOT, "humble")


class TestMaskOnMapGrid(unittest.TestCase):
    def test_geometry_and_unknown_fill(self):
        bounds = bounds_from_params(ZONES["/**"]["ros__parameters"])
        grid = keepout_mask_on_grid(bounds, ["yellow"], width=220, height=160, resolution=0.05,
                                    origin_x=-1.0, origin_y=-6.5, free=-1)
        self.assertEqual(grid.shape, (160, 220))
        self.assertEqual(set(np.unique(grid)), {-1, KEEPOUT})
        x0, y0, x1, y1 = bounds["yellow"]
        col = int(((x0 + x1) / 2 + 1.0) / 0.05)
        row = int(((y0 + y1) / 2 + 6.5) / 0.05)
        self.assertEqual(grid[row, col], KEEPOUT)
        self.assertEqual(grid[int(6.5 / 0.05), int(1.0 / 0.05)], -1)  # start zone centre


if __name__ == "__main__":
    unittest.main()
