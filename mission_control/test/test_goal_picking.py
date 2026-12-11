from math import floor

import pytest
from first_responder_interfaces.srv import EstimateTravelTime
from rclpy.task import Future

from mission_control.controller import estimate_summary, fastest
from mission_control.zones import map_pose

OK = EstimateTravelTime.Response.OK
UNREACHABLE = EstimateTravelTime.Response.UNREACHABLE


def answered(seconds, status=OK):
    response = EstimateTravelTime.Response(status=status)
    response.travel_time.sec = floor(seconds)
    response.travel_time.nanosec = round((seconds - floor(seconds)) * 1e9)
    future = Future()
    future.set_result(response)
    return future


def failed():
    future = Future()
    future.set_exception(RuntimeError("service died"))
    return future


A, B, C = (map_pose(x, 0.0, 0.0) for x in (1.0, 2.0, 3.0))


def fastest_goal(requests):
    best = fastest(requests)
    return None if best is None else best[1]


def test_picks_shortest_travel_time_including_nanoseconds():
    requests = [(A, answered(2.5)), (B, answered(2.25)), (C, answered(3))]
    assert fastest(requests) == (2.25, B)
    assert fastest_goal(requests) is B


def test_tie_goes_to_first_request():
    assert fastest_goal([(A, answered(2)), (B, answered(2))]) is A


@pytest.mark.parametrize(
    "unusable",
    [
        answered(0.5, status=UNREACHABLE),
        answered(0.5, status=EstimateTravelTime.Response.NOT_READY),
        answered(0.5, status=EstimateTravelTime.Response.INVALID_REQUEST),
        answered(-0.5),
        failed(),
    ],
)
def test_skips_unusable_estimates(unusable):
    assert fastest_goal([(A, unusable), (B, answered(4))]) is B


def test_zero_seconds_is_reachable():
    assert fastest_goal([(A, answered(1)), (B, answered(0))]) is B


def test_none_when_nothing_is_reachable():
    assert fastest_goal([(A, failed()), (B, answered(1, status=UNREACHABLE))]) is None
    assert fastest_goal([]) is None


def test_summary_says_why_no_goal_is_usable():
    pending = Future()
    requests = [(A, answered(1, status=UNREACHABLE)), (B, answered(1, status=UNREACHABLE)),
                (C, pending), (A, failed()), (B, answered(1, status=EstimateTravelTime.Response.NOT_READY))]
    assert estimate_summary(requests) == "2 unreachable, 1 no answer, 1 failed, 1 not ready"
