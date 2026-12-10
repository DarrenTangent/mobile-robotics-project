"""Exercise the practice driver's permission and action results without a ROS graph."""

import asyncio
from unittest.mock import Mock

import pytest
from first_responder_interfaces.msg import MissionStatus
from rclpy.task import Future
from std_srvs.srv import SetBool

from mission_control.rc_navigation import RcNavigation


@pytest.fixture
def active_leg():
    node = RcNavigation.__new__(RcNavigation)
    node.goal = Mock(is_cancel_requested=False)
    node.result = Future()
    node.permission = Mock()
    node.on_status(MissionStatus(state=MissionStatus.RUNNING, goal_outstanding=True, pose_ready=True))
    return node


def allowed(node):
    return node.permission.publish.call_args.args[0].data


def test_permission_requires_fresh_status_goal_and_localization(active_leg):
    node = active_leg
    assert allowed(node)
    node.status.pose_ready = False
    node.tick()
    assert not allowed(node)
    node.status.pose_ready = True
    node.status.goal_outstanding = False
    node.tick()
    assert not allowed(node)
    node.status.goal_outstanding = True
    node.status_time -= 2.0
    node.tick()
    assert not allowed(node)
    assert node.result.result() is False


@pytest.mark.parametrize("reached", [True, False])
def test_operator_result_revokes_permission_and_completes_once(active_leg, reached):
    handle = active_leg.goal
    request = SetBool.Request(data=reached)
    assert active_leg.finish_goal(request, SetBool.Response()).success
    assert not allowed(active_leg)
    assert not active_leg.finish_goal(request, SetBool.Response()).success
    asyncio.run(active_leg.execute(handle))
    (handle.succeed if reached else handle.abort).assert_called_once()
    assert active_leg.goal is None
    active_leg.tick()
    assert not allowed(active_leg)


def test_stop_and_action_cancel_revoke_gamepad(active_leg):
    handle = active_leg.goal
    active_leg.on_status(MissionStatus(state=MissionStatus.STOPPING))
    assert not allowed(active_leg)
    handle.is_cancel_requested = True
    active_leg.tick()
    asyncio.run(active_leg.execute(handle))
    handle.canceled.assert_called_once()


def test_premapping_and_ready_with_no_goal(active_leg):
    active_leg.goal = active_leg.result = None
    active_leg.on_status(MissionStatus(state=MissionStatus.PREMAPPING))
    assert allowed(active_leg)
    active_leg.on_status(MissionStatus(state=MissionStatus.READY))
    assert not allowed(active_leg)
