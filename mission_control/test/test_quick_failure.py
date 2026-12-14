"""After a goal fails at once, wait before the next goal (quick_failure_pause).

Foxy's bt_navigator can crash on the goal right after one that failed at once; navigation
respawns it, and this pause gives it time to come back. Off by default (Ryan's behaviour,
test_controller_flow.py); the shared zone file sets it to 2 s.
"""

import uuid

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from rclpy.context import Context
from rclpy.parameter import Parameter

from mission_control import controller as controller_module
from mission_control.controller import MissionController
from mission_control.mock_world import MOCK_ZONE_BOUNDS

from test_controller_flow import (  # noqa: E402
    SCAN_SECONDS, Clock, FakeNavigation, FakeTravelTime, FakeTrigger, start_in_red)


@pytest.fixture
def rig(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(controller_module, "monotonic", clock)
    monkeypatch.setenv("ROS_DOMAIN_ID", "180")
    context = Context()
    rclpy.init(context=context)
    node = MissionController(
        context=context,
        namespace=f"/quick_{uuid.uuid4().hex}",
        parameter_overrides=[
            *[Parameter(name, value=bounds) for name, bounds in MOCK_ZONE_BOUNDS.items()],
            Parameter("blue_exit_pose", value=[6.0, 8.0, 0.0]),
            Parameter("scan_seconds", value=SCAN_SECONDS),
            Parameter("quick_failure_pause", value=2.0),
        ],
    )
    node.navigation.destroy()
    travel, navigation = FakeTravelTime(), FakeNavigation()
    node.cost, node.navigation = travel, navigation
    node.mapping_start, node.mapping_stop = FakeTrigger(), FakeTrigger()
    rig = type("Rig", (), {})()
    rig.node, rig.clock, rig.travel, rig.navigation = node, clock, travel, navigation
    yield rig
    node.destroy_node()
    rclpy.shutdown(context=context)


def send_first_viewpoint(rig):
    start_in_red(rig)
    rig.node.tick()
    rig.travel.answer_all(5.0, 2.0)
    rig.node.tick()
    assert len(rig.navigation.sent) == 1


def test_instant_failure_waits_before_the_next_goal(rig):
    send_first_viewpoint(rig)
    rig.navigation.reject_last()                       # failed at once (same clock instant)
    asked = len(rig.travel.requests)
    rig.clock.now += 1.0
    rig.node.tick()
    assert len(rig.travel.requests) == asked           # still waiting
    rig.clock.now += 1.1
    rig.node.tick()
    assert len(rig.travel.requests) > asked            # after 2 s: next round of estimates


def test_a_slow_failure_moves_on_at_once(rig):
    send_first_viewpoint(rig)
    rig.clock.now += 5.0                               # the goal ran for a while first
    rig.navigation.accept_last(GoalStatus.STATUS_ABORTED)
    asked = len(rig.travel.requests)
    rig.node.tick()
    assert len(rig.travel.requests) > asked
