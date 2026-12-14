"""Exit on the real sheets (0.76 x 1.07 m): the exit counts once the whole car is inside.

Switched on by the shared zone file (exit_headings: reference, exit_require_containment: true);
with the defaults the controller behaves as before (test_controller_flow.py).
"""

from math import pi
import uuid

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from first_responder_interfaces.msg import ExitClue
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.context import Context
from rclpy.parameter import Parameter

from mission_control import controller as controller_module
from mission_control.controller import MissionController
from mission_control.zones import ZoneBounds, footprint_inside, map_pose

from test_controller_flow import Clock, FakeNavigation, FakeTravelTime, FakeTrigger, start  # noqa: E402

SHEETS = {  # Mapping's court frame, (0,0) = the red corner; the real sheets
    "red_zone_bounds": [0.0, 0.0, 0.76, 1.07],
    "blue_zone_bounds": [5.62, 8.65, 6.38, 9.72],
    "green_zone_bounds": [0.0, 8.65, 0.76, 9.72],
    "yellow_zone_bounds": [5.62, 0.0, 6.38, 1.07],
}
BLUE_EXIT = [6.0, 9.1, pi / 2]          # car centre on the sheet centre, facing into the end wall


@pytest.fixture
def rig(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(controller_module, "monotonic", clock)
    monkeypatch.setenv("ROS_DOMAIN_ID", "179")
    context = Context()
    rclpy.init(context=context)
    node = MissionController(
        context=context,
        namespace=f"/exit_{uuid.uuid4().hex}",
        parameter_overrides=[
            *[Parameter(name, value=bounds) for name, bounds in SHEETS.items()],
            Parameter("blue_exit_pose", value=BLUE_EXIT),
            Parameter("exit_headings", value="reference"),
            Parameter("exit_require_containment", value=True),
            Parameter("require_declared_start", value=False),  # the zone is inferred from the pose
        ],
    )
    node.navigation.destroy()
    travel, navigation = FakeTravelTime(), FakeNavigation()
    node.cost, node.navigation = travel, navigation
    node.mapping_start, node.mapping_stop = FakeTrigger(), FakeTrigger()
    node.target_gain = lambda viewpoint: 0.0        # take a known exit at once
    rig = type("Rig", (), {})()
    rig.node, rig.clock, rig.travel, rig.navigation = node, clock, travel, navigation
    yield rig
    node.destroy_node()
    rclpy.shutdown(context=context)


def pose(node, x, y, yaw):
    message = PoseWithCovarianceStamped()
    message.header.frame_id = "map"
    message.pose.pose = map_pose(x, y, yaw).pose
    node.on_pose(message)


def drive_to_exit(rig):
    """Start in red, learn the blue exit, accept the single exit estimate: one exit goal sent."""
    pose(rig.node, 0.38, 0.5, 0.0)
    start(rig)
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    rig.node.tick()
    assert len(rig.travel.requests) == 1               # one heading only: along the sheet
    rig.travel.answer_all(5.0)
    rig.node.tick()
    assert len(rig.navigation.sent) == 1
    sent = rig.navigation.sent[-1][0].pose
    assert (sent.position.x, sent.position.y) == pytest.approx((6.0, 9.1))
    assert sent.orientation.z == pytest.approx(0.7071, abs=1e-3)   # +90 deg


def test_footprint_inside():
    sheet = ZoneBounds(5.62, 8.65, 6.38, 9.72)
    assert footprint_inside(sheet, 6.0, 9.1, pi / 2, 0.40, 0.30, 0.085)        # centred, along the sheet
    assert not footprint_inside(sheet, 6.0, 8.70, pi / 2, 0.40, 0.30, 0.085)   # rear sticks out
    assert not footprint_inside(sheet, 6.2, 9.1, pi / 2, 0.40, 0.30, 0.085)    # side sticks out
    assert not footprint_inside(sheet, 6.0, 9.1, pi / 2, 0.40, 0.30, 0.085, margin=0.25)


def test_exit_counts_as_soon_as_the_whole_car_is_inside(rig):
    drive_to_exit(rig)
    handle = rig.navigation.accept_last_pending()
    pose(rig.node, 6.0, 8.5, pi / 2)                   # still on the way in
    assert rig.node.outcome is None
    pose(rig.node, 6.05, 9.0, pi / 2 + 0.1)            # off the goal, but wholly inside
    assert rig.node.outcome == "exit_goal_reached"
    assert handle.cancel_requested                     # Nav2 stopped; no need to settle


def test_nav2_success_with_the_car_partly_outside_retries_deeper(rig):
    drive_to_exit(rig)
    pose(rig.node, 6.0, 8.72, pi / 2)                  # Nav2 "reached" (0.38 m short): rear outside
    rig.navigation.accept_last(GoalStatus.STATUS_SUCCEEDED)
    assert rig.node.outcome is None
    assert len(rig.navigation.sent) == 2               # sent again, deeper into the sheet
    deeper = rig.navigation.sent[-1][0].pose.position
    assert deeper.y > 9.1
    pose(rig.node, 6.0, 9.05, pi / 2)
    assert rig.node.outcome == "exit_goal_reached"


def test_gives_up_after_the_retries(rig):
    drive_to_exit(rig)
    pose(rig.node, 6.0, 8.3, pi / 2)                   # never gets in
    for _ in range(3):                                 # the first try and 2 retries
        rig.navigation.accept_last(GoalStatus.STATUS_ABORTED)
    assert rig.node.outcome == "exit_goal_failed"
    assert len(rig.navigation.sent) == 3
