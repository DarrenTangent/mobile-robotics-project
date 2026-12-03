from math import floor
from types import SimpleNamespace
import uuid

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from first_responder_interfaces.msg import ExitClue
from first_responder_interfaces.srv import EstimateTravelTime
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
from rclpy.context import Context
from rclpy.parameter import Parameter
from rclpy.task import Future

from mission_control import controller as controller_module
from mission_control.controller import MissionController
from mission_control.state import Estimating
from mission_control.mock_world import MOCK_ZONE_BOUNDS
from mission_control.zones import map_pose

SCAN_SECONDS = 0.2
VIEWPOINTS = [(3.0, 2.0), (1.0, 1.0)]


class FakeTravelTime:
    def __init__(self):
        self.requests = []

    def service_is_ready(self):
        return True

    def call_async(self, request):
        future = Future()
        self.requests.append((request, future))
        return future

    def goals(self):
        return [(r.goal.pose.position.x, r.goal.pose.position.y) for r, _ in self.requests]

    def answer(self, index, seconds, status=EstimateTravelTime.Response.OK):
        response = EstimateTravelTime.Response(status=status)
        response.travel_time.sec = floor(seconds)
        response.travel_time.nanosec = round((seconds - floor(seconds)) * 1e9)
        self.requests[index][1].set_result(response)

    def answer_all(self, *seconds):
        start = len(self.requests) - len(seconds)
        for offset, value in enumerate(seconds):
            self.answer(start + offset, value)


class FakeNavigation:
    def __init__(self):
        self.sent = []

    def server_is_ready(self):
        return True

    def send_goal_async(self, goal):
        future = Future()
        self.sent.append((goal.pose, future))
        return future

    def goals(self):
        return [(pose.pose.position.x, pose.pose.position.y) for pose, _ in self.sent]

    def accept_last(self, status):
        result = Future()
        handle = SimpleNamespace(accepted=True, get_result_async=lambda: result)
        self.sent[-1][1].set_result(handle)
        result.set_result(SimpleNamespace(status=status))

    def reject_last(self):
        self.sent[-1][1].set_result(SimpleNamespace(accepted=False))

    def accept_last_pending(self):
        handle = PendingGoal()
        self.sent[-1][1].set_result(handle)
        return handle


class PendingGoal:
    accepted = True

    def __init__(self):
        self.result = Future()
        self.cancel_requested = False

    def get_result_async(self):
        return self.result

    def cancel_goal_async(self):
        self.cancel_requested = True
        return Future()


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def rig(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(controller_module, "monotonic", clock)
    context = Context()
    rclpy.init(context=context, domain_id=178)
    node = MissionController(
        context=context,
        namespace=f"/flow_{uuid.uuid4().hex}",
        parameter_overrides=[
            *[Parameter(name, value=bounds) for name, bounds in MOCK_ZONE_BOUNDS.items()],
            Parameter("blue_exit_pose", value=[6.0, 8.0, 0.0]),
            Parameter("scan_seconds", value=SCAN_SECONDS),
        ],
    )
    node.navigation.destroy()
    travel, navigation = FakeTravelTime(), FakeNavigation()
    node.cost, node.navigation = travel, navigation
    yield SimpleNamespace(node=node, clock=clock, travel=travel, navigation=navigation)
    node.destroy_node()
    rclpy.shutdown(context=context)


def publish_pose(node, x, y):
    message = PoseWithCovarianceStamped()
    message.header.frame_id = "map"
    message.pose.pose = map_pose(x, y, 0.0).pose
    node.on_pose(message)


def publish_viewpoints(node, points):
    message = PoseArray()
    message.header.frame_id = "map"
    message.poses = [map_pose(x, y, 0.0).pose for x, y in points]
    node.on_viewpoints(message)


def start_in_red(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 0.0, 0.0)


def test_does_nothing_before_start_zone_is_known(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 3.0, 4.0)
    rig.node.tick()
    assert rig.travel.requests == []


def test_sends_fastest_viewpoint_and_never_estimates_it_again(rig):
    start_in_red(rig)
    rig.node.tick()
    assert rig.travel.goals() == VIEWPOINTS
    rig.travel.answer_all(5.0, 2.0)
    rig.node.tick()
    assert rig.navigation.goals() == [(1.0, 1.0)]

    rig.node.tick()
    assert len(rig.travel.requests) == 2, "no estimates while navigating"
    rig.navigation.accept_last(GoalStatus.STATUS_SUCCEEDED)

    rig.clock.now += SCAN_SECONDS - 0.01
    rig.node.tick()
    assert len(rig.travel.requests) == 2, "dwells for scan_seconds after a viewpoint"
    rig.clock.now += 0.01
    rig.node.tick()
    assert rig.travel.goals()[2:] == [(3.0, 2.0)]


def test_failed_viewpoint_retries_immediately_without_it(rig):
    start_in_red(rig)
    rig.node.tick()
    rig.travel.answer_all(5.0, 2.0)
    rig.node.tick()
    rig.navigation.reject_last()
    rig.node.tick()
    assert rig.travel.goals()[2:] == [(3.0, 2.0)]


def test_aborted_viewpoint_counts_as_failed(rig):
    start_in_red(rig)
    rig.node.tick()
    rig.travel.answer_all(5.0, 2.0)
    rig.node.tick()
    rig.navigation.accept_last(GoalStatus.STATUS_ABORTED)
    rig.node.tick()
    assert rig.travel.goals()[2:] == [(3.0, 2.0)]


def test_unreachable_round_backs_off_then_retries(rig):
    start_in_red(rig)
    rig.node.tick()
    rig.travel.answer(0, 1.0, status=EstimateTravelTime.Response.UNREACHABLE)
    rig.travel.answer(1, -1.0)
    rig.node.tick()
    assert rig.navigation.sent == []

    rig.clock.now += 0.24
    rig.node.tick()
    assert len(rig.travel.requests) == 2
    rig.clock.now += 0.01
    rig.node.tick()
    assert rig.travel.goals()[2:] == VIEWPOINTS


def test_estimate_timeout_cancels_round_and_backs_off(rig):
    start_in_red(rig)
    rig.node.tick()
    rig.travel.answer(0, 5.0)
    rig.clock.now += 0.99
    rig.node.tick()
    assert not rig.travel.requests[1][1].cancelled()

    rig.clock.now += 0.01
    rig.node.tick()
    assert rig.travel.requests[1][1].cancelled()
    assert rig.navigation.sent == []

    rig.clock.now += 0.24
    rig.node.tick()
    assert len(rig.travel.requests) == 2
    rig.clock.now += 0.01
    rig.node.tick()
    assert len(rig.travel.requests) == 4


def test_no_viewpoints_left_keeps_polling_every_tick(rig):
    publish_pose(rig.node, 0.0, 0.0)
    rig.node.tick()
    assert rig.travel.requests == []
    publish_viewpoints(rig.node, [(3.0, 2.0)])
    rig.node.tick()
    assert rig.travel.goals() == [(3.0, 2.0)]


def test_clue_mid_round_drops_viewpoint_estimates_for_exit(rig):
    start_in_red(rig)
    rig.node.tick()
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    assert all(future.cancelled() for _, future in rig.travel.requests)
    rig.node.tick()
    assert rig.travel.goals()[2:] == [(6.0, 8.0)] * 3


def test_clue_seen_before_start_zone_is_used_once_start_is_known(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    publish_pose(rig.node, 0.0, 0.0)
    rig.node.tick()
    assert rig.travel.goals() == [(6.0, 8.0)] * 3


def test_start_zone_clue_is_ignored(rig):
    start_in_red(rig)
    rig.node.on_clue(ExitClue(color=ExitClue.RED))
    rig.node.tick()
    assert rig.travel.goals() == VIEWPOINTS


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        (GoalStatus.STATUS_SUCCEEDED, "exit_goal_reached"),
        (GoalStatus.STATUS_ABORTED, "exit_goal_failed"),
    ],
)
def test_exit_attempt_is_final(rig, status, outcome):
    start_in_red(rig)
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    rig.node.tick()
    rig.travel.answer_all(3.0, 1.0, 2.0)
    rig.node.tick()
    sent_pose = rig.navigation.sent[-1][0].pose
    fastest_heading = rig.travel.requests[1][0].goal.pose.orientation.z
    assert sent_pose.orientation.z == pytest.approx(fastest_heading)
    assert rig.node.outcome is None

    rig.navigation.accept_last(status)
    assert rig.node.outcome == outcome
    rig.clock.now += 10
    rig.node.tick()
    assert len(rig.travel.requests) == 3
    assert len(rig.navigation.sent) == 1


def test_rejected_exit_is_final(rig):
    start_in_red(rig)
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    rig.node.tick()
    rig.travel.answer_all(3.0, 1.0, 2.0)
    rig.node.tick()
    rig.navigation.reject_last()
    assert rig.node.outcome == "exit_goal_failed"


EXIT = (6.0, 8.0)


def starts(travel):
    return [(r.start.pose.position.x, r.start.pose.position.y) for r, _ in travel.requests]


def know_blue_exit_in_red(rig, gains):
    rig.node.target_gain = lambda viewpoint: gains.get(
        (viewpoint.pose.position.x, viewpoint.pose.position.y), 0.0
    )
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    start_in_red(rig)
    rig.node.tick()


def test_post_star_round_asks_exit_first_then_gainful_detours(rig):
    know_blue_exit_in_red(rig, {(3.0, 2.0): 5.0})
    assert rig.travel.goals() == [EXIT] * 3 + [(3.0, 2.0)] + [EXIT] * 3
    assert starts(rig.travel) == [(0.0, 0.0)] * 4 + [(3.0, 2.0)] * 3


def test_worthwhile_detour_is_searched_then_the_robot_exits(rig):
    know_blue_exit_in_red(rig, {(3.0, 2.0): 5.0})
    rig.travel.answer_all(60.0, 70.0, 80.0, 10.0, 50.0, 60.0, 70.0)
    rig.node.tick()
    assert rig.navigation.goals() == [(3.0, 2.0)]
    assert rig.node.phase.kind == "search viewpoint"

    rig.navigation.accept_last(GoalStatus.STATUS_SUCCEEDED)
    rig.clock.now += SCAN_SECONDS
    rig.node.tick()
    assert rig.travel.goals()[7:] == [EXIT] * 3, "a searched viewpoint is not priced again"
    rig.travel.answer_all(40.0, 30.0, 50.0)
    rig.node.tick()
    assert rig.navigation.goals() == [(3.0, 2.0), EXIT]
    assert rig.node.phase.kind == "exit"


def test_detour_that_costs_more_than_it_gains_is_skipped(rig):
    know_blue_exit_in_red(rig, {(3.0, 2.0): 1.0})
    rig.travel.answer_all(60.0, 70.0, 80.0, 10.0, 400.0, 410.0, 420.0)
    rig.node.tick()
    assert rig.navigation.goals() == [EXIT]
    assert rig.node.phase.kind == "exit"


def test_unanswered_detour_estimates_fall_back_to_the_exit_at_timeout(rig):
    know_blue_exit_in_red(rig, {(3.0, 2.0): 5.0})
    rig.travel.answer(0, 60.0)
    rig.travel.answer(1, 70.0)
    rig.travel.answer(2, 80.0)
    rig.clock.now += 0.99
    rig.node.tick()
    assert rig.navigation.sent == [], "waits for detour estimates until the timeout"

    rig.clock.now += 0.01
    rig.node.tick()
    assert rig.navigation.goals() == [EXIT]
    assert all(future.cancelled() for _, future in rig.travel.requests[3:])


def test_mission_clock_starts_at_the_first_goal(rig):
    publish_pose(rig.node, 0.0, 0.0)
    rig.clock.now += 700
    rig.node.tick()
    assert rig.node.outcome is None, "waiting for viewpoints does not run the clock"
    publish_viewpoints(rig.node, VIEWPOINTS)
    rig.node.tick()
    rig.travel.answer_all(5.0, 2.0)
    rig.node.tick()
    assert rig.navigation.goals() == [(1.0, 1.0)]

    rig.clock.now += 599.99
    rig.node.tick()
    assert rig.node.outcome is None
    rig.clock.now += 0.01
    rig.node.tick()
    assert rig.node.outcome == "deadline_reached"


def test_deadline_while_estimating_cancels_the_round(rig):
    start_in_red(rig)
    rig.node.tick()
    rig.travel.answer_all(5.0, 2.0)
    rig.node.tick()
    rig.navigation.accept_last(GoalStatus.STATUS_SUCCEEDED)
    rig.clock.now += SCAN_SECONDS
    rig.node.tick()
    assert isinstance(rig.node.phase, Estimating)

    rig.clock.now += 600
    rig.node.tick()
    assert rig.node.outcome == "deadline_reached"
    assert rig.travel.requests[2][1].cancelled()
    rig.clock.now += 10
    rig.node.tick()
    assert len(rig.travel.requests) == 3, "no estimates after the deadline"


@pytest.mark.filterwarnings("error:Unhandled exception in done callback")
def test_deadline_while_navigating_cancels_the_goal_and_ignores_its_result(rig):
    know_blue_exit_in_red(rig, {})
    rig.travel.answer_all(3.0, 1.0, 2.0)
    rig.node.tick()
    goal = rig.navigation.accept_last_pending()

    rig.clock.now += 600
    rig.node.tick()
    assert goal.cancel_requested
    assert rig.node.outcome == "deadline_reached"
    goal.result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
    assert rig.node.outcome == "deadline_reached", "a late result does not change the outcome"


@pytest.mark.filterwarnings("error:Unhandled exception in done callback")
def test_goal_accepted_after_the_deadline_is_cancelled(rig):
    know_blue_exit_in_red(rig, {})
    rig.travel.answer_all(3.0, 1.0, 2.0)
    rig.node.tick()
    rig.clock.now += 600
    rig.node.tick()
    assert rig.node.outcome == "deadline_reached"

    goal = rig.navigation.accept_last_pending()
    assert goal.cancel_requested
    assert rig.node.outcome == "deadline_reached"
