"""Parameter builder and CLAUDE.md rule checks. ROS-free: run with

    python -m pytest test          (or)    python -m unittest discover -s test
"""

import copy
import sys
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from first_responder_navigation.params import (  # noqa: E402
    MAX_PADDED_HALF_WIDTH, ParamError, build_params, check_bt_xml, derive, load_yaml, wrap_namespace)

NAV2 = load_yaml(PKG / "config" / "nav2_params.yaml")
ROBOT = load_yaml(PKG / "config" / "robot.yaml")
ZONES = load_yaml(PKG / "config" / "arena_zones.yaml")
BT = PKG / "behavior_trees" / "navigate_no_spin.xml"


def build(nav2=None, robot=None, zones=None, **kw):
    return build_params(nav2 or NAV2, robot or ROBOT, zones or ZONES, bt_xml=str(BT), **kw)


def zones_with(**changes):
    z = copy.deepcopy(ZONES)
    z["/**"]["ros__parameters"].update(changes)
    return z


def _walk(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


class TestBuild(unittest.TestCase):
    def test_default_config_builds(self):
        params, _ = build()
        self.assertFalse([v for v in _walk(params) if isinstance(v, str) and "${" in v], "unresolved placeholder")

    def test_values_come_from_robot_yaml(self):
        params, _ = build()
        smac = params["planner_server"]["ros__parameters"]["GridBased"]
        v = ROBOT["vehicle"]
        self.assertAlmostEqual(smac["minimum_turning_radius"],
                               v["minimum_turning_radius"] * v["turning_radius_margin"], places=4)
        self.assertGreater(smac["minimum_turning_radius"], v["minimum_turning_radius"])  # steering headroom
        self.assertIsInstance(smac["minimum_turning_radius"], float)
        fp = params["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"]
        self.assertEqual(fp, params["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])

    def test_footprint_geometry(self):
        d = derive(ROBOT)
        v = ROBOT["vehicle"]
        self.assertAlmostEqual(d["padded_half_width"], v["width"] / 2 + v["footprint_padding"])
        # base_link at the rear axle: closest padded edge is the rear one.
        rear = v["length"] / 2 - v["base_link_to_center"] + v["footprint_padding"]
        self.assertAlmostEqual(d["inscribed_radius"], min(rear, d["padded_half_width"]))
        stop = d["stop_polygon"]
        self.assertEqual(len(stop), 8)
        self.assertGreater(stop[0], v["base_link_to_center"] + v["length"] / 2)

    def test_integer_numbers_become_doubles(self):
        robot = copy.deepcopy(ROBOT)
        robot["vehicle"]["minimum_turning_radius"] = 1
        params, _ = build(robot=robot)
        self.assertIsInstance(params["planner_server"]["ros__parameters"]["GridBased"]["minimum_turning_radius"], float)

    def test_cost_service_matches_controller(self):
        params, _ = build()
        rpp = params["controller_server"]["ros__parameters"]["FollowPath"]
        cost = params["cost_service"]["ros__parameters"]
        self.assertEqual(cost["max_linear_vel"], rpp["desired_linear_vel"])
        self.assertEqual(cost["cost_scaling_dist"], rpp["cost_scaling_dist"])

    def test_namespace_topics(self):
        params, _ = build(namespace="robot")
        gcm = params["global_costmap"]["global_costmap"]["ros__parameters"]
        self.assertEqual(gcm["keepout_filter"]["filter_info_topic"], "/robot/costmap_filter_info")
        self.assertEqual(params["costmap_filter_info_server"]["ros__parameters"]["mask_topic"],
                         "/robot/keepout_filter_mask")
        self.assertIn("robot", wrap_namespace(params, "/robot"))

    def test_start_zone_optional(self):
        params, _ = build()
        self.assertEqual(params["keepout_mask"]["ros__parameters"]["start_zone"], "")
        params, _ = build(start_zone="blue")
        self.assertEqual(params["keepout_mask"]["ros__parameters"]["start_zone"], "blue")

    def test_unknown_placeholder_rejected(self):
        nav2 = copy.deepcopy(NAV2)
        nav2["bt_navigator"]["ros__parameters"]["global_frame"] = "${frames.nope}"
        with self.assertRaises(ParamError):
            build(nav2=nav2)


class TestRules(unittest.TestCase):
    def assertRejected(self, nav2=None, robot=None, **kw):
        with self.assertRaises(ParamError):
            build(nav2=nav2, robot=robot, **kw)

    def test_padded_half_width_limit(self):
        robot = copy.deepcopy(ROBOT)
        robot["vehicle"]["width"] = 2 * MAX_PADDED_HALF_WIDTH
        self.assertRejected(robot=robot)

    def _nav2_with(self, path, value):
        nav2 = copy.deepcopy(NAV2)
        node = nav2
        *parents, last = path.split(".")
        for p in parents:
            node = node[p]
        node[last] = value
        return nav2

    def test_forward_only_planner(self):
        self.assertRejected(nav2=self._nav2_with("planner_server.ros__parameters.GridBased.motion_model_for_search",
                                                 "REEDS_SHEPP"))

    def test_unknown_not_free(self):
        self.assertRejected(nav2=self._nav2_with("planner_server.ros__parameters.GridBased.allow_unknown", True))
        self.assertRejected(nav2=self._nav2_with(
            "global_costmap.global_costmap.ros__parameters.track_unknown_space", False))

    def test_no_reversing_or_rotate_in_place(self):
        base = "controller_server.ros__parameters.FollowPath."
        self.assertRejected(nav2=self._nav2_with(base + "allow_reversing", True))
        self.assertRejected(nav2=self._nav2_with(base + "use_rotate_to_heading", True))

    def test_no_spin_behaviour(self):
        nav2 = self._nav2_with("behavior_server.ros__parameters.behavior_plugins", ["spin", "backup", "wait"])
        nav2["behavior_server"]["ros__parameters"]["spin"] = {"plugin": "nav2_behaviors/Spin"}
        self.assertRejected(nav2=nav2)

    # Exit fit is a WARNING since the real sheets (0.76 x 1.07 m): no Nav2 tolerance a car can meet
    # guarantees the whole car is inside, so Mission Control judges containment.
    def exit_warnings(self, **kw):
        _, warnings = build(**kw)
        return [w for w in warnings if "exit:" in w]

    def test_exit_fit_warns_not_refuses(self):
        self.assertTrue(self.exit_warnings())            # default 0.30 m / 1 rad on 0.76 x 1.07 sheets

    def test_exit_fits_with_a_tight_tolerance(self):
        nav2 = self._nav2_with("controller_server.ros__parameters.general_goal_checker.xy_goal_tolerance", 0.05)
        nav2["controller_server"]["ros__parameters"]["general_goal_checker"]["yaw_goal_tolerance"] = 0.1
        self.assertEqual(self.exit_warnings(nav2=nav2), [])   # along the sheet the car does fit

    def test_exit_pose_near_zone_edge_warned(self):
        b = ZONES["/**"]["ros__parameters"]["yellow_zone_bounds"]
        self.assertTrue(any("yellow" in w for w in self.exit_warnings(
            zones=zones_with(yellow_exit_pose=[b[2] - 0.05, (b[1] + b[3]) / 2, 0.0]))))

    def test_long_car_warned_at_exit(self):
        robot = copy.deepcopy(ROBOT)
        robot["vehicle"]["length"] = 1.2
        self.assertTrue(self.exit_warnings(robot=robot))

    def test_missing_zone_rejected(self):
        z = copy.deepcopy(ZONES)
        del z["/**"]["ros__parameters"]["green_zone_bounds"]
        self.assertRejected(zones=z)

    def test_inflation_factor_must_match_controller(self):
        self.assertRejected(nav2=self._nav2_with(
            "controller_server.ros__parameters.FollowPath.inflation_cost_scaling_factor", 3.0))

    def test_bad_start_zone(self):
        self.assertRejected(start_zone="purple")

    def test_short_stop_polygon_warns(self):
        robot = copy.deepcopy(ROBOT)
        robot["collision_monitor"]["stop_front_extension"] = 0.01
        _, warnings = build(robot=robot)
        self.assertTrue(any("braking distance" in w for w in warnings))


class TestBehaviourTree(unittest.TestCase):
    def test_shipped_tree_passes(self):
        check_bt_xml(BT, ROBOT)

    def test_spin_rejected(self):
        text = BT.read_text(encoding="utf-8").replace('<Wait server_timeout="1000" wait_duration="2"/>', '<Spin spin_dist="1.57"/>')
        tmp = Path(__file__).with_name("_tmp_spin.xml")
        tmp.write_text(text, encoding="utf-8")
        try:
            with self.assertRaises(ParamError):
                check_bt_xml(tmp, ROBOT)
        finally:
            tmp.unlink()


if __name__ == "__main__":
    unittest.main()
