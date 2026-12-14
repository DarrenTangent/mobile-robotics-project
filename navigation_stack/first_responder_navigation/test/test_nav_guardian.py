"""nav_guardian: which bt_navigator to restart (never another domain's or namespace's)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from first_responder_navigation.nav_guardian_node import next_transition, pick_pids
    from lifecycle_msgs.msg import State, Transition
except ImportError as e:  # rclpy / nav2_msgs missing off the robot
    raise unittest.SkipTest(f"ROS not available: {e}")

BT = "/opt/ros/foxy/lib/nav2_bt_navigator/bt_navigator"


class TestPickPids(unittest.TestCase):
    def test_only_own_domain_and_namespace(self):
        procs = [
            (10, ["python3", BT, "--ros-args", "-r", "__ns:=/"], {"ROS_DOMAIN_ID": "43"}),   # ours
            (11, ["python3", BT, "--ros-args", "-r", "__ns:=/"], {"ROS_DOMAIN_ID": "45"}),   # another team's
            (12, [BT, "--ros-args", "-r", "__ns:=/robot"], {"ROS_DOMAIN_ID": "43"}),          # other namespace
            (13, ["/usr/bin/python3", "/opt/ros/foxy/bin/ros2", "launch", "x"], {"ROS_DOMAIN_ID": "43"}),
        ]
        self.assertEqual(pick_pids(procs, "nav2_bt_navigator/bt_navigator", "43", "/"), [10])
        self.assertEqual(pick_pids(procs, "nav2_bt_navigator/bt_navigator", "43", "/robot"), [12])
        self.assertEqual(pick_pids([(1, [BT], {})], "nav2_bt_navigator/bt_navigator", "0", "/"), [1])


class TestNextTransition(unittest.TestCase):
    def test_rules(self):
        self.assertIsNone(next_transition(State.PRIMARY_STATE_UNCONFIGURED, False))           # bringup in progress
        self.assertEqual(next_transition(State.PRIMARY_STATE_UNCONFIGURED, True), Transition.TRANSITION_CONFIGURE)
        self.assertEqual(next_transition(State.PRIMARY_STATE_INACTIVE, True), Transition.TRANSITION_ACTIVATE)
        self.assertEqual(next_transition(State.PRIMARY_STATE_UNCONFIGURED, False, True), Transition.TRANSITION_CONFIGURE)


if __name__ == "__main__":
    unittest.main()
