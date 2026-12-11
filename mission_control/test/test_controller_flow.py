from math import floor
from types import SimpleNamespace
import uuid

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from first_responder_interfaces.msg import ExitClue, ReportedTarget, ReportedTargets, StandeeDetection
from first_responder_interfaces.srv import EstimateTravelTime
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
from rclpy.context import Context
from rclpy.parameter import Parameter
from rclpy.task import Future
from std_srvs.srv import Trigger

from mission_control import controller as controller_module
from mission_control.controller import MissionController
from mission_control.state import (
    FINISHED, PREMAPPING, READY, RUNNING, STOPPED, STOPPING, Estimating, Premapping,
)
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


class FakeTrigger:
    """A mapping/premap_* client whose calls the test answers."""

    def __init__(self):
        self.calls = []
        self.ready = True

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        future = Future()
        self.calls.append(future)
        return future

    def answer(self, success=True, message="ok"):
        self.calls[-1].set_result(Trigger.Response(success=success, message=message))


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def rig(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(controller_module, "monotonic", clock)
    monkeypatch.setenv("ROS_DOMAIN_ID", "178")
    context = Context()
    rclpy.init(context=context)
    node = MissionController(
        context=context,
        namespace=f"/flow_{uuid.uuid4().hex}",
        parameter_overrides=[
            *[Parameter(name, value=bounds) for name, bounds in MOCK_ZONE_BOUNDS.items()],
            Parameter("blue_exit_pose", value=[6.0, 8.0, 0.0]),
            Parameter("scan_seconds", value=SCAN_SECONDS),
            # Most flows infer the zone from the pose; the declared-start tests turn this on.
            Parameter("require_declared_start", value=False),
        ],
    )
    node.navigation.destroy()
    travel, navigation = FakeTravelTime(), FakeNavigation()
    node.cost, node.navigation = travel, navigation
    node.mapping_start, node.mapping_stop = FakeTrigger(), FakeTrigger()
    yield SimpleNamespace(
        node=node, clock=clock, travel=travel, navigation=navigation,
        mapping_start=node.mapping_start, mapping_stop=node.mapping_stop,
    )
    node.destroy_node()
    rclpy.shutdown(context=context)


def start(rig):
    success, message = rig.node.start()
    assert success, message
    return message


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


def no_search_gain(rig):
    """Price every detour at zero, so a known exit is taken at once."""
    rig.node.target_gain = lambda viewpoint: 0.0


def start_in_red(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 0.0, 0.0)
    start(rig)


def test_does_nothing_before_start(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 0.0, 0.0)
    rig.node.tick()
    assert rig.node.start_zone == ExitClue.RED
    assert rig.travel.requests == []


def test_start_is_refused_outside_a_start_zone(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 3.0, 4.0)
    assert rig.node.start() == (False, "The car is not inside exactly one start zone")
    rig.node.tick()
    assert rig.travel.requests == []
    assert rig.node.state == READY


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
    assert rig.node.phase.reason == "no reachable goal: 1 unreachable, 1 negative time"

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
    start(rig)
    rig.node.tick()
    assert rig.travel.requests == []
    publish_viewpoints(rig.node, [(3.0, 2.0)])
    rig.node.tick()
    assert rig.travel.goals() == [(3.0, 2.0)]


def test_clue_mid_round_drops_viewpoint_estimates_for_exit(rig):
    no_search_gain(rig)
    start_in_red(rig)
    rig.node.tick()
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    assert all(future.cancelled() for _, future in rig.travel.requests)
    rig.node.tick()
    assert rig.travel.goals()[2:] == [(6.0, 8.0)] * 3


def test_clue_seen_before_start_zone_is_used_once_start_is_known(rig):
    no_search_gain(rig)
    publish_viewpoints(rig.node, VIEWPOINTS)
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    publish_pose(rig.node, 0.0, 0.0)
    start(rig)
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
    no_search_gain(rig)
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
    no_search_gain(rig)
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
    start(rig)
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


# Operator lifecycle: mission/start, mission/stop, mission/reset and mission/status


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def last_status(rig):
    return rig.status.messages[-1]


@pytest.fixture
def status_rig(rig):
    rig.status = RecordingPublisher()
    rig.node.status = rig.status
    rig.manual = RecordingPublisher()
    rig.node.manual_control = rig.manual
    return rig


def navigate_to_first_viewpoint(rig):
    start_in_red(rig)
    rig.node.tick()
    rig.travel.answer_all(5.0, 2.0)
    rig.node.tick()
    assert rig.navigation.goals() == [(1.0, 1.0)]


def test_start_needs_a_fresh_pose(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 0.0, 0.0)
    rig.clock.now += 1.01
    assert rig.node.start() == (False, "No fresh pose in the map frame")
    assert rig.node.state == READY


def test_start_needs_navigation(rig):
    publish_pose(rig.node, 0.0, 0.0)
    rig.navigation.server_is_ready = lambda: False
    success, message = rig.node.start()
    assert not success and "navigate_to_pose" in message


def test_duplicate_start_keeps_the_running_run(rig):
    navigate_to_first_viewpoint(rig)
    assert rig.node.start() == (True, "Run 1 is already running")
    assert rig.node.run_id == 1
    assert len(rig.navigation.sent) == 1


def test_start_zone_is_kept_for_the_run(rig):
    start_in_red(rig)
    publish_pose(rig.node, 6.0, 0.0)
    assert rig.node.start_zone == ExitClue.RED


def test_stop_while_estimating_cancels_the_round(rig):
    start_in_red(rig)
    rig.node.tick()
    assert rig.node.stop() == (True, "Stopping run 1")
    assert rig.node.state == STOPPED
    assert all(future.cancelled() for _, future in rig.travel.requests)
    rig.clock.now += 10
    rig.node.tick()
    assert len(rig.travel.requests) == 2
    assert rig.navigation.sent == []


def test_stop_cancels_an_accepted_goal_and_waits_for_it(rig):
    navigate_to_first_viewpoint(rig)
    goal = rig.navigation.accept_last_pending()
    rig.node.stop()
    assert goal.cancel_requested
    assert rig.node.state == STOPPING
    goal.result.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
    assert rig.node.state == STOPPED
    rig.node.tick()
    assert len(rig.travel.requests) == 2, "no estimates after stopping"


@pytest.mark.filterwarnings("error:Unhandled exception in done callback")
def test_stop_during_goal_acceptance_cancels_the_late_goal(rig):
    navigate_to_first_viewpoint(rig)
    rig.node.stop()
    assert rig.node.state == STOPPING
    goal = rig.navigation.accept_last_pending()
    assert goal.cancel_requested
    assert rig.node.state == STOPPING
    goal.result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
    assert rig.node.state == STOPPED, "a goal that finished anyway still ends the stop"


def test_stop_during_goal_acceptance_ends_when_the_goal_is_rejected(rig):
    navigate_to_first_viewpoint(rig)
    rig.node.stop()
    rig.navigation.reject_last()
    assert rig.node.state == STOPPED


def test_repeated_stop_is_harmless(rig):
    navigate_to_first_viewpoint(rig)
    rig.node.stop()
    assert rig.node.stop() == (True, "Run 1 is STOPPING; nothing to stop")
    assert rig.node.state == STOPPING


def test_stop_preserves_the_run_and_freezes_the_clock(rig):
    navigate_to_first_viewpoint(rig)
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    rig.clock.now += 30
    rig.navigation.reject_last()
    rig.node.stop()
    rig.clock.now += 100
    assert rig.node.elapsed(rig.clock.now) == pytest.approx(30)
    assert rig.node.exit_color == ExitClue.BLUE
    assert len(rig.node.attempted_viewpoints) == 1


def test_reset_is_refused_until_the_run_is_stopped(rig):
    navigate_to_first_viewpoint(rig)
    assert rig.node.reset() == (False, "Run 1 is RUNNING; stop it first")
    goal = rig.navigation.accept_last_pending()
    rig.node.stop()
    assert rig.node.reset() == (False, "Run 1 is STOPPING; stop it first")
    goal.result.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
    assert rig.node.reset() == (True, "Run 2 is ready")


def test_reset_clears_the_run_without_sending_a_goal(rig):
    navigate_to_first_viewpoint(rig)
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    rig.navigation.reject_last()
    rig.node.stop()
    rig.node.reset()
    assert rig.node.state == READY
    assert rig.node.run_id == 2
    assert rig.node.elapsed(rig.clock.now) == 0.0
    assert rig.node.exit_color is None
    assert rig.node.observed_clues == []
    assert rig.node.attempted_viewpoints == []
    assert rig.node.start_zone == ExitClue.RED, "taken from the last pose"
    rig.clock.now += 10
    rig.node.tick()
    assert len(rig.navigation.sent) == 1


def test_reset_after_the_deadline_waits_for_the_cancelled_goal(rig):
    navigate_to_first_viewpoint(rig)
    goal = rig.navigation.accept_last_pending()
    rig.clock.now += 600
    rig.node.tick()
    assert rig.node.state == FINISHED
    assert rig.node.reset() == (False, "Waiting for the last navigation goal to terminate")
    goal.result.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
    assert rig.node.reset() == (True, "Run 2 is ready")


def test_finished_run_can_be_reset_and_run_again(rig):
    know_blue_exit_in_red(rig, {})
    rig.travel.answer_all(3.0, 1.0, 2.0)
    rig.node.tick()
    rig.navigation.accept_last(GoalStatus.STATUS_SUCCEEDED)
    assert rig.node.state == FINISHED
    assert rig.node.reset()[0]
    publish_pose(rig.node, 0.0, 0.0)
    start(rig)
    assert rig.node.state == RUNNING
    rig.node.tick()
    assert rig.travel.goals()[3:] == VIEWPOINTS, "the old clue no longer picks the exit"


def test_clue_from_before_the_reset_is_ignored(rig):
    navigate_to_first_viewpoint(rig)
    rig.navigation.reject_last()
    rig.node.stop()
    rig.node.reset()
    stale = ExitClue(color=ExitClue.BLUE)
    stale.stamp.sec = 1
    rig.node.on_clue(stale)
    assert rig.node.observed_clues == []
    fresh = ExitClue(color=ExitClue.BLUE)
    fresh.stamp = rig.node.get_clock().now().to_msg()
    rig.node.on_clue(fresh)
    assert rig.node.observed_clues == [ExitClue.BLUE]


def test_services_report_the_handler_result(rig):
    publish_pose(rig.node, 3.0, 4.0)
    response = rig.node.service(rig.node.start)(Trigger.Request(), Trigger.Response())
    assert not response.success
    assert response.message == "The car is not inside exactly one start zone"


def test_status_follows_the_run(status_rig):
    rig = status_rig
    rig.node.publish_status()
    status = last_status(rig)
    assert (status.state, status.run_id, status.start_zone) == (READY, 1, ExitClue.UNKNOWN)
    assert status.zones_configured and not status.pose_ready
    assert status.deadline.sec == 600

    navigate_to_first_viewpoint(rig)
    status = last_status(rig)
    assert status.state == RUNNING
    assert status.phase == "Navigating(search viewpoint)"
    assert status.start_zone == ExitClue.RED
    assert (status.viewpoints_attempted, status.viewpoints_total) == (1, 2)
    assert status.goal_outstanding and status.pose_ready

    rig.clock.now += 0.5
    rig.node.publish_status()
    elapsed = last_status(rig).elapsed
    assert (elapsed.sec, elapsed.nanosec) == (0, 500_000_000)

    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    assert list(last_status(rig).observed_clues) == [ExitClue.BLUE]
    assert last_status(rig).exit_color == ExitClue.BLUE

    rig.node.stop()
    assert last_status(rig).state == STOPPING
    rig.navigation.reject_last()
    assert (last_status(rig).state, last_status(rig).goal_outstanding) == (STOPPED, False)

    rig.node.reset()
    status = last_status(rig)
    assert (status.state, status.run_id, status.exit_color) == (READY, 2, ExitClue.UNKNOWN)
    assert (status.elapsed.sec, status.elapsed.nanosec) == (0, 0)


def test_finished_status_names_the_outcome(status_rig):
    rig = status_rig
    know_blue_exit_in_red(rig, {})
    rig.travel.answer_all(3.0, 1.0, 2.0)
    rig.node.tick()
    rig.navigation.accept_last(GoalStatus.STATUS_SUCCEEDED)
    assert (last_status(rig).state, last_status(rig).outcome) == (FINISHED, "exit_goal_reached")


# Premapping: mission/premap_start and mission/premap_stop drive mapping/premap_*


def start_premapping(rig):
    assert rig.node.premap_start() == (True, "Asked mapping to start premapping")
    rig.mapping_start.answer(message="Recording premap 1")
    assert rig.node.phase == Premapping("recording")


def test_premapping_waits_for_mapping_to_confirm_the_start(rig):
    rig.node.premap_start()
    assert rig.node.state == PREMAPPING
    assert rig.node.phase.step == "starting"
    assert len(rig.mapping_start.calls) == 1
    rig.mapping_start.answer()
    assert rig.node.phase == Premapping("recording")


def test_runs_cannot_start_while_premapping(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 0.0, 0.0)
    start_premapping(rig)
    assert rig.node.start() == (False, "Premapping is in progress; stop it first")
    rig.node.tick()
    assert rig.travel.requests == []


def test_premapping_stop_waits_for_mapping_then_returns_to_ready(rig):
    start_premapping(rig)
    publish_pose(rig.node, 0.0, 0.0)
    assert rig.node.premap_stop() == (True, "Asked mapping to stop premapping")
    assert rig.node.phase.step == "stopping"
    assert rig.node.premap_stop() == (True, "Already waiting for mapping to stop")
    assert len(rig.mapping_stop.calls) == 1
    rig.mapping_stop.answer(message="Saved premap 1")
    assert rig.node.state == READY
    assert rig.node.start_zone == ExitClue.RED, "start zone tracked again from the last pose"
    start(rig)


def test_premapping_needs_ready(rig):
    navigate_to_first_viewpoint(rig)
    assert rig.node.premap_start() == (False, "Premapping needs READY; run 1 is RUNNING")
    assert rig.mapping_start.calls == []


def test_premapping_needs_the_mapping_service(rig):
    rig.mapping_start.ready = False
    assert rig.node.premap_start() == (
        False, "The mapping/premap_start service is not available"
    )
    assert rig.node.state == READY


def test_premapping_start_refused_by_mapping_returns_to_ready(rig):
    rig.node.premap_start()
    rig.mapping_start.answer(success=False, message="No point cloud")
    assert rig.node.state == READY


def test_premapping_stop_refused_by_mapping_keeps_recording(rig):
    start_premapping(rig)
    rig.node.premap_stop()
    rig.mapping_stop.answer(success=False, message="Disk full")
    assert rig.node.phase == Premapping("recording")
    assert rig.node.premap_stop()[0], "the operator can try again"
    assert len(rig.mapping_stop.calls) == 2


def test_premapping_stop_is_refused_until_the_start_is_confirmed(rig):
    rig.node.premap_start()
    assert rig.node.premap_stop() == (
        False, "Mapping has not confirmed the start yet; try again"
    )
    assert rig.mapping_stop.calls == []


def test_unanswered_premapping_start_times_out_to_ready(rig):
    rig.node.premap_start()
    rig.clock.now += 4.99
    rig.node.tick()
    assert rig.node.state == PREMAPPING
    rig.clock.now += 0.01
    rig.node.tick()
    assert rig.node.state == READY
    assert rig.mapping_start.calls[0].cancelled()
    rig.mapping_start.answer()
    assert rig.node.state == READY, "a late answer is ignored"


def test_unanswered_premapping_stop_times_out_to_recording(rig):
    start_premapping(rig)
    rig.node.premap_stop()
    rig.clock.now += 30
    rig.node.tick()
    assert rig.node.phase == Premapping("recording")
    rig.mapping_stop.answer()
    assert rig.node.phase == Premapping("recording"), "a late answer is ignored"


def test_premapping_stop_outside_premapping_is_harmless(rig):
    assert rig.node.premap_stop() == (True, "Not premapping; nothing to stop")
    assert rig.mapping_stop.calls == []


def test_run_clock_after_premapping(rig):
    start_premapping(rig)
    rig.clock.now += 100
    rig.node.premap_stop()
    rig.mapping_stop.answer()
    navigate_to_first_viewpoint(rig)
    rig.clock.now += 5
    assert rig.node.elapsed(rig.clock.now) == pytest.approx(5)


def test_status_reports_premapping(status_rig):
    rig = status_rig
    rig.node.premap_start()
    status = last_status(rig)
    assert (status.state, status.phase, status.mapping_ready) == (
        PREMAPPING, "Premapping(starting)", True
    )
    rig.mapping_start.answer()
    assert last_status(rig).phase == "Premapping(recording)"
    rig.mapping_stop.ready = False
    rig.node.publish_status()
    assert not last_status(rig).mapping_ready


def test_manual_control_is_allowed_only_while_premapping(status_rig):
    rig = status_rig

    def allowed():
        return rig.manual.messages[-1].data

    rig.node.publish_status()
    assert not allowed()
    rig.node.premap_start()
    assert allowed(), "the gamepad drives from the start request on"
    rig.mapping_start.answer()
    rig.node.premap_stop()
    assert allowed(), "still mapping while mapping saves"
    rig.mapping_stop.answer()
    assert not allowed()

    navigate_to_first_viewpoint(rig)
    assert not any(message.data for message in rig.manual.messages[-3:])
    rig.node.stop()
    assert not allowed()
    assert len(rig.manual.messages) == len(rig.status.messages), "sent with every status"


def detect(node, x, y):
    message = StandeeDetection(x=x, y=y, target_class=StandeeDetection.SAFE)
    message.header.frame_id = "map"
    node.on_detection(message)


def test_detections_within_the_match_radius_count_as_one_standee(rig):
    detect(rig.node, 1.0, 1.0)
    detect(rig.node, 1.5, 1.4)
    detect(rig.node, 3.0, 1.0)
    odom = StandeeDetection(x=9.0, y=9.0)
    odom.header.frame_id = "odom"
    rig.node.on_detection(odom)
    assert rig.node.standees == [(1.0, 1.0), (3.0, 1.0)]


def test_flat_gain_shares_unfound_standees_among_unvisited_viewpoints(rig):
    start_in_red(rig)
    detect(rig.node, 1.0, 1.0)
    detect(rig.node, 3.0, 1.0)
    viewpoint = rig.node.viewpoints[0]
    assert rig.node.target_gain(viewpoint) == pytest.approx(10 / 2 * 0.5 * 80 / 12)
    rig.node.attempted_viewpoints.append(rig.node.viewpoints[1].pose)
    assert rig.node.target_gain(viewpoint) == pytest.approx(10 * 0.5 * 80 / 12)


def test_search_gain_uses_reported_targets_for_the_current_run(rig):
    start_in_red(rig)
    detect(rig.node, 1.0, 1.0)
    detect(rig.node, 3.0, 1.0)
    viewpoint = rig.node.viewpoints[0]
    report = ReportedTargets(run_id=rig.node.run_id, targets=[ReportedTarget(x=1.0, y=1.0)])
    report.header.frame_id = "map"
    rig.node.on_reported_targets(report)
    assert rig.node.target_gain(viewpoint) == pytest.approx(11 / 2 * 0.5 * 80 / 12)

    report = ReportedTargets(run_id=rig.node.run_id + 1)
    report.header.frame_id = "map"
    rig.node.on_reported_targets(report)
    assert rig.node.target_gain(viewpoint) == pytest.approx(11 / 2 * 0.5 * 80 / 12)


def test_after_the_star_an_early_run_detours_to_search_before_exiting(rig):
    rig.node.on_clue(ExitClue(color=ExitClue.BLUE))
    start_in_red(rig)
    rig.node.tick()
    assert rig.travel.goals() == [EXIT] * 3 + [(3.0, 2.0)] + [EXIT] * 3 + [(1.0, 1.0)] + [EXIT] * 3
    rig.travel.answer_all(60.0, 70.0, 80.0, 10.0, 50.0, 60.0, 70.0, 5.0, 55.0, 65.0, 75.0)
    rig.node.tick()
    assert rig.node.phase.kind == "search viewpoint"


# The declared start: the operator picks the start zone and heading (dashboard or ros2 param).

class Recorder:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def recording(rig):
    rig.node.initial_pose, rig.node.start_pose = Recorder(), Recorder()
    return rig.node.initial_pose, rig.node.start_pose


def yaw_of(pose):
    from math import atan2
    q = pose.orientation
    return atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def test_declared_start_resets_localization_at_the_zone_centre(rig):
    initial, start_pose = recording(rig)
    success, message = rig.node.declare_start("blue", 90)
    assert success, message
    assert rig.node.start_zone == ExitClue.BLUE
    (sent,) = initial.messages
    assert sent.header.frame_id == "map"
    assert (sent.pose.pose.position.x, sent.pose.pose.position.y) == (6.0, 8.0)  # blue's centre
    assert yaw_of(sent.pose.pose) == pytest.approx(1.5708, abs=1e-4)
    assert sent.pose.covariance[0] == sent.pose.covariance[7] == pytest.approx(0.01)
    assert start_pose.messages[-1].pose == sent.pose.pose
    assert "blue zone at (6.00, 8.00), heading 90 deg" in message


def test_declared_zone_ignores_the_pose_and_allows_start(rig):
    publish_viewpoints(rig.node, VIEWPOINTS)
    recording(rig)
    assert rig.node.declare_start("red", 45)[0]
    publish_pose(rig.node, 3.0, 4.0)  # drifted out of every zone before Start
    assert rig.node.start_zone == ExitClue.RED
    assert start(rig) == "Run 1 started in the red zone"


def test_declare_is_refused_outside_ready(rig):
    initial, _ = recording(rig)
    start_in_red(rig)
    assert rig.node.declare_start("blue", 0) == (
        False, "The start can be declared only in READY; run 1 is RUNNING")
    assert rig.node.start_zone == ExitClue.RED
    assert initial.messages == []


@pytest.mark.parametrize("zone, heading, reason", [
    ("purple", 0, "Unknown start zone 'purple'; use red, blue, green or yellow"),
    ("red", "north", "The heading must be a number of degrees, not 'north'"),
])
def test_bad_declaration_changes_nothing(rig, zone, heading, reason):
    initial, _ = recording(rig)
    assert rig.node.declare_start(zone, heading) == (False, reason)
    assert rig.node.declared_start is None
    assert initial.messages == []


def test_clearing_the_declaration_infers_the_zone_from_the_pose_again(rig):
    _, start_pose = recording(rig)
    publish_pose(rig.node, 6.0, 8.0)  # in blue
    assert rig.node.declare_start("red", 0)[0]
    assert rig.node.start_zone == ExitClue.RED
    assert rig.node.declare_start("", 0) == (True, "Cleared; the start zone follows the car's pose again")
    assert rig.node.start_zone == ExitClue.BLUE
    assert start_pose.messages[-1].header.frame_id == ""


def test_reset_keeps_the_declared_start_and_resets_localization_again(rig):
    initial, _ = recording(rig)
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 0.0, 0.0)
    assert rig.node.declare_start("red", 30)[0]
    start(rig)
    rig.node.stop()
    rig.node.tick()
    publish_pose(rig.node, 3.0, 4.0)
    assert rig.node.reset()[0]
    assert rig.node.start_zone == ExitClue.RED
    assert len(initial.messages) == 2
    assert initial.messages[1].pose.pose == initial.messages[0].pose.pose


def test_declare_through_parameters(rig):
    initial, _ = recording(rig)
    result = rig.node.set_parameters_atomically([
        Parameter("start_zone", value="green"), Parameter("start_heading_deg", value=180.0)])
    assert result.successful, result.reason
    assert rig.node.start_zone == ExitClue.GREEN
    assert yaw_of(initial.messages[-1].pose.pose) == pytest.approx(3.14159, abs=1e-4)
    refused = rig.node.set_parameters_atomically([Parameter("start_zone", value="pink")])
    assert not refused.successful
    assert "Unknown start zone 'pink'" in refused.reason
    assert rig.node.get_parameter("start_zone").value == "green"
    assert rig.node.start_zone == ExitClue.GREEN


def test_start_needs_a_declared_start_when_required(rig):
    recording(rig)
    rig.node.require_declared_start = True
    publish_viewpoints(rig.node, VIEWPOINTS)
    publish_pose(rig.node, 0.0, 0.0)  # in red, but only inferred
    assert rig.node.start() == (False, "Declare the start zone and heading first")
    assert rig.node.state == READY
    assert rig.node.declare_start("red", 0)[0]
    assert start(rig) == "Run 1 started in the red zone"


def test_declared_start_is_required_by_default():
    context = Context()
    rclpy.init(context=context)
    try:
        node = MissionController(context=context, namespace=f"/default_{uuid.uuid4().hex}")
        assert node.require_declared_start is True
        node.destroy_node()
    finally:
        rclpy.shutdown(context=context)
