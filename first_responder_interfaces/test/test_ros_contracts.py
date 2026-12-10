import time
import uuid

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import PoseArray, PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient, ActionServer
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Header

from first_responder_interfaces.msg import ExitClue, MissionStatus, SheetDetection, StandeeDetection
from first_responder_interfaces.srv import EstimateTravelTime


@pytest.fixture
def ros_nodes(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "177")  # rclpy.init has no domain_id on Foxy
    context = Context()
    rclpy.init(context=context)
    executor = SingleThreadedExecutor(context=context)
    namespace = f"/contract_test_{uuid.uuid4().hex}"
    provider = Node("provider", namespace=namespace, context=context)
    controller = Node("controller", namespace=namespace, context=context)
    executor.add_node(provider)
    executor.add_node(controller)
    try:
        yield provider, controller, executor
    finally:
        executor.shutdown()
        controller.destroy_node()
        provider.destroy_node()
        rclpy.shutdown(context=context)


def spin_until(executor, condition, description):
    deadline = time.monotonic() + 5.0
    while not condition():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            pytest.fail(f"Timed out waiting for {description}")
        executor.spin_once(timeout_sec=min(remaining, 0.05))


def map_pose(x, y, heading_quaternion=(0.0, 1.0)):
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.header.stamp = Time(sec=10, nanosec=100)
    pose.pose.position.x = x
    pose.pose.position.y = y
    pose.pose.orientation.z, pose.pose.orientation.w = heading_quaternion
    return pose


def localization_pose():
    stamped_pose = map_pose(0.5, 1.0)
    message = PoseWithCovarianceStamped(header=stamped_pose.header)
    message.pose.pose = stamped_pose.pose
    message.pose.covariance[0] = 0.04
    message.pose.covariance[7] = 0.09
    message.pose.covariance[35] = 0.01
    return message


def standee_detection():
    return StandeeDetection(
        header=Header(frame_id="map", stamp=Time(sec=10, nanosec=100)),
        x=1.5,
        y=2.0,
        target_class=StandeeDetection.INJURED,
    )


def sheet_detection():
    return SheetDetection(
        header=Header(frame_id="odom", stamp=Time(sec=10, nanosec=100)),
        x=3.0,
        y=1.84,
        color=SheetDetection.BLUE,
        confidence=0.75,
    )


def exit_clue():
    return ExitClue(stamp=Time(sec=10, nanosec=100), color=ExitClue.BLUE)


@pytest.mark.parametrize(
    ("topic", "message_type", "message_factory"),
    [
        ("localization/pose", PoseWithCovarianceStamped, localization_pose),
        ("perception/standee_detections", StandeeDetection, standee_detection),
        ("perception/exit_clue", ExitClue, exit_clue),
        ("perception/sheet_detections", SheetDetection, sheet_detection),
    ],
)
def test_controller_receives_topic_message(ros_nodes, topic, message_type, message_factory):
    provider, controller, executor = ros_nodes
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    received = []
    controller.create_subscription(message_type, topic, received.append, qos)
    publisher = provider.create_publisher(message_type, topic, qos)
    spin_until(executor, lambda: publisher.get_subscription_count() == 1, topic)

    message = message_factory()
    publisher.publish(message)
    spin_until(executor, lambda: bool(received), f"message on {topic}")
    assert received[0] == message


def test_viewpoint_snapshot_reaches_late_controller(ros_nodes):
    provider, controller, executor = ros_nodes
    topic = "exploration/viewpoints"
    qos = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    publisher = provider.create_publisher(PoseArray, topic, qos)
    first = map_pose(1.0, 2.0)
    second = map_pose(3.0, 4.0, (1.0, 0.0))
    snapshot = PoseArray(header=first.header, poses=[first.pose, second.pose])
    publisher.publish(snapshot)

    received = []
    controller.create_subscription(PoseArray, topic, received.append, qos)
    spin_until(executor, lambda: bool(received), "retained viewpoint snapshot")
    assert received[0] == snapshot


def test_mission_status_reaches_late_operator(ros_nodes):
    controller, operator, executor = ros_nodes
    topic = "mission/status"
    qos = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    publisher = controller.create_publisher(MissionStatus, topic, qos)
    status = MissionStatus(
        run_id=2,
        state=MissionStatus.STOPPED,
        phase="Stopped",
        elapsed=Duration(sec=95, nanosec=250_000_000),
        deadline=Duration(sec=600),
        start_zone=ExitClue.RED,
        exit_color=ExitClue.BLUE,
        observed_clues=[ExitClue.RED, ExitClue.BLUE],
        viewpoints_total=4,
        viewpoints_attempted=3,
        zones_configured=True,
        pose_ready=True,
    )
    status.header.stamp = Time(sec=10, nanosec=100)
    publisher.publish(MissionStatus(run_id=1, state=MissionStatus.RUNNING))
    publisher.publish(status)

    received = []
    operator.create_subscription(MissionStatus, topic, received.append, qos)
    spin_until(executor, lambda: bool(received), "retained mission status")
    assert received == [status], "a late operator sees only the current state"


def test_travel_time_service_supports_explicit_start_and_unreachable_goal(ros_nodes):
    provider, controller, executor = ros_nodes
    endpoint = "navigation/estimate_travel_time"
    requests = []

    def estimate(request, response):
        requests.append(request)
        if request.start.header.frame_id != "map" or request.goal.header.frame_id != "map":
            response.status = EstimateTravelTime.Response.INVALID_REQUEST
        elif request.goal.pose.position.x == 9.0:
            response.status = EstimateTravelTime.Response.UNREACHABLE
        else:
            response.status = EstimateTravelTime.Response.OK
            response.travel_time = Duration(sec=7, nanosec=250_000_000)
        return response

    provider.create_service(EstimateTravelTime, endpoint, estimate)
    client = controller.create_client(EstimateTravelTime, endpoint)
    spin_until(executor, client.service_is_ready, endpoint)
    start = map_pose(3.0, 2.0, (1.0, 0.0))
    goal = map_pose(4.0, 1.0)
    request = EstimateTravelTime.Request(start=start, goal=goal)
    future = client.call_async(request)
    spin_until(executor, future.done, "travel time estimate")

    assert requests[0] == request
    assert future.result().status == EstimateTravelTime.Response.OK
    assert future.result().travel_time == Duration(sec=7, nanosec=250_000_000)

    unreachable = EstimateTravelTime.Request(start=start, goal=map_pose(9.0, 1.0))
    future = client.call_async(unreachable)
    spin_until(executor, future.done, "unreachable result")
    assert future.result().status == EstimateTravelTime.Response.UNREACHABLE

    invalid = EstimateTravelTime.Request(start=map_pose(3.0, 2.0), goal=goal)
    invalid.start.header.frame_id = "odom"
    future = client.call_async(invalid)
    spin_until(executor, future.done, "invalid request result")
    assert future.result().status == EstimateTravelTime.Response.INVALID_REQUEST


def test_controller_sends_nav2_goal_and_receives_result(ros_nodes):
    provider, controller, executor = ros_nodes
    endpoint = "navigate_to_pose"
    goals = []

    def execute(goal_handle):
        goals.append(goal_handle.request.pose)
        goal_handle.succeed()
        return NavigateToPose.Result()

    server = ActionServer(provider, NavigateToPose, endpoint, execute)
    client = ActionClient(controller, NavigateToPose, endpoint)
    try:
        spin_until(executor, client.server_is_ready, endpoint)
        goal = map_pose(3.0, 2.0, (1.0, 0.0))
        accepted = client.send_goal_async(NavigateToPose.Goal(pose=goal))
        spin_until(executor, accepted.done, "goal acceptance")
        assert accepted.result().accepted

        result = accepted.result().get_result_async()
        spin_until(executor, result.done, "navigation result")
        assert goals == [goal]
        assert result.result().status == GoalStatus.STATUS_SUCCEEDED
    finally:
        client.destroy()
        server.destroy()
