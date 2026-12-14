from math import pi, radians, sin
import time
import uuid

import pytest
import rclpy
from first_responder_interfaces.msg import ExitClue
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_srvs.srv import Trigger

from mission_control.controller import MissionController
from mission_control.mock_world import MOCK_ZONE_BOUNDS, MockWorld
from mission_control.zones import exit_approach_headings, map_pose


@pytest.mark.parametrize(
    ("offset_x", "offset_y", "reference_degrees", "expected_degrees"),
    [
        (1.0, 1.0, 30, (0, 30, 90)),
        (-1.0, 1.0, 0, (90, 135, 180)),
        (-1.0, -1.0, 210, (-180, -150, -90)),
        (1.0, -1.0, 90, (-90, -45, 0)),
    ],
)
def test_exit_approach_stays_in_corner_quadrant(
    offset_x, offset_y, reference_degrees, expected_degrees
):
    headings = exit_approach_headings(offset_x, offset_y, radians(reference_degrees))
    assert headings == pytest.approx(tuple(radians(angle) for angle in expected_degrees))


@pytest.mark.parametrize(
    ("start", "expected_start_zone"),
    [((0.0, 0.0), ExitClue.RED), ((6.0, 0.0), ExitClue.GREEN)],
)
def test_search_infers_start_zone_and_routes_to_detected_exit(
    monkeypatch, start, expected_start_zone
):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setenv("ROS_DOMAIN_ID", "177")
    context = Context()
    rclpy.init(context=context)
    executor = SingleThreadedExecutor(context=context)
    namespace = f"/mock_mission_test_{uuid.uuid4().hex}"
    mock = MockWorld(context=context, namespace=namespace)
    mock.pose = map_pose(0.0, 4.0, 0.0).pose
    controller = MissionController(
        context=context,
        namespace=namespace,
        parameter_overrides=[
            *[Parameter(name, value=bounds) for name, bounds in MOCK_ZONE_BOUNDS.items()],
            Parameter("blue_exit_pose", value=[6.0, 8.0, 0.0]),
            Parameter("scan_seconds", value=0.2),
            Parameter("require_declared_start", value=False),
        ],
    )
    executor.add_node(mock)
    executor.add_node(controller)
    try:
        deadline = time.monotonic() + 3
        while controller.pose is None and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        assert controller.pose is not None
        assert controller.start_zone is None
        assert not mock.estimates

        mock.pose = map_pose(*start, 0.0).pose
        start_service = mock.create_client(Trigger, "mission/start")
        deadline = time.monotonic() + 5
        response = None
        while (response is None or not response.success) and time.monotonic() < deadline:
            # Retry until the controller sees the new pose and the mock's servers.
            future = start_service.call_async(Trigger.Request())
            while not future.done() and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
            response = future.result() if future.done() else None
        assert response is not None and response.success, response
        assert controller.run_id == 1

        deadline = time.monotonic() + 8
        while controller.outcome is None and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)

        assert controller.outcome == "exit_goal_reached"
        deadline = time.monotonic() + 3
        while controller.pose.pose.position.y != 8.0 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        assert controller.pose.pose.position.y == 8.0
        assert controller.pose.pose.orientation.z == pytest.approx(sin(pi / 8))
        assert controller.start_zone == expected_start_zone
        assert controller.exit_color == ExitClue.BLUE
        assert len(controller.standees) == 1
        assert mock.goals == [(3.0, 2.0), (6.0, 8.0)]
        assert (start, (1.0, 1.0)) in mock.estimates
        assert ((3.0, 2.0), (6.0, 8.0)) in mock.estimates
    finally:
        executor.shutdown()
        controller.navigation.destroy()
        mock.navigation.destroy()
        controller.destroy_node()
        mock.destroy_node()
        rclpy.shutdown(context=context)
