from math import atan2, hypot
from time import monotonic, sleep

import rclpy
from first_responder_interfaces.msg import ExitClue, MissionStatus, StandeeDetection
from first_responder_interfaces.srv import EstimateTravelTime
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from .controller import STATUS_QOS, shutdown
from .zones import map_pose

DRIVE_STEP_SECONDS = 0.05

MOCK_VIEWPOINTS = [(1.0, 1.0, 0.0), (3.0, 2.0, 0.5)]
MOCK_EXIT = [6.0, 8.0, 0.0]
MOCK_ZONE_BOUNDS = {
    "red_zone_bounds": [-0.75, -0.75, 0.75, 0.75],
    "blue_zone_bounds": [5.25, 7.25, 6.75, 8.75],
    "green_zone_bounds": [5.25, -0.75, 6.75, 0.75],
    "yellow_zone_bounds": [-0.75, 7.25, 0.75, 8.75],
}


class MockWorld(Node):
    """Stand-in for localization, mapping, perception and Navigation.

    With `drive_speed` 0 the car teleports to each goal. With a positive speed in m/s it
    drives there in a straight line in real time and honors cancellation, so a run can be
    watched and stopped from the dashboard. That mode needs a multi-threaded executor.
    """

    def __init__(self, **kwargs):
        super().__init__("mock_world", **kwargs)
        self.drive_speed = self.declare_parameter("drive_speed", 0.0).value
        self.pose = map_pose(0.0, 0.0, 0.0).pose
        self.goals = []
        self.estimates = []
        self.revealed_clue = False
        self.run_id = None

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.viewpoints = self.create_publisher(PoseArray, "exploration/viewpoints", qos)
        self.localization = self.create_publisher(
            PoseWithCovarianceStamped, "localization/pose", 10
        )
        self.detections = self.create_publisher(
            StandeeDetection, "perception/standee_detections", 10
        )
        self.clues = self.create_publisher(ExitClue, "perception/exit_clue", 10)
        self.create_service(
            EstimateTravelTime, "navigation/estimate_travel_time", self.on_estimate
        )
        self.navigation = ActionServer(
            self,
            NavigateToPose,
            "navigate_to_pose",
            self.on_goal,
            callback_group=ReentrantCallbackGroup(),
            cancel_callback=lambda goal_handle: CancelResponse.ACCEPT,
        )
        self.create_subscription(MissionStatus, "mission/status", self.on_status, STATUS_QOS)
        self.premapping = False
        self.premap_runs = 0
        self.create_service(Trigger, "mapping/premap_start", self.on_premap_start)
        self.create_service(Trigger, "mapping/premap_stop", self.on_premap_stop)
        self.create_timer(0.1, self.publish_observations)
        self.viewpoints.publish(
            PoseArray(
                header=self.header(),
                poses=[map_pose(*values).pose for values in MOCK_VIEWPOINTS],
            )
        )

    def header(self):
        return Header(frame_id="map", stamp=self.get_clock().now().to_msg())

    def publish_observations(self):
        localization = PoseWithCovarianceStamped(header=self.header())
        localization.pose.pose = self.pose
        localization.pose.covariance[0] = 0.01
        localization.pose.covariance[7] = 0.01
        localization.pose.covariance[35] = 0.02
        self.localization.publish(localization)

        if self.revealed_clue:
            header = self.header()
            self.detections.publish(
                StandeeDetection(header=header, x=3.5, y=2.5, target_class=StandeeDetection.SAFE)
            )
            self.clues.publish(ExitClue(stamp=header.stamp, color=ExitClue.BLUE))

    def on_estimate(self, request, response):
        start = request.start.pose.position
        goal = request.goal.pose.position
        self.estimates.append(((start.x, start.y), (goal.x, goal.y)))
        blocked_viewpoint = (goal.x, goal.y) == MOCK_VIEWPOINTS[0][:2]
        blocked_exit_heading = (
            (goal.x, goal.y) == tuple(MOCK_EXIT[:2])
            and request.goal.pose.orientation.z == 0.0
        )
        if blocked_viewpoint or blocked_exit_heading:
            response.status = EstimateTravelTime.Response.UNREACHABLE
        else:
            response.status = EstimateTravelTime.Response.OK
            distance = hypot(goal.x - start.x, goal.y - start.y)
            duration = round(distance / (self.drive_speed or 1.0) * 1e9)
            response.travel_time.sec, response.travel_time.nanosec = divmod(duration, 10**9)
        return response

    def on_goal(self, goal_handle):
        target = goal_handle.request.pose.pose
        self.goals.append((target.position.x, target.position.y))
        if self.drive_speed > 0 and not self.drive(goal_handle, target):
            self.get_logger().info("Goal cancelled; the car stopped")
            goal_handle.canceled()
            return NavigateToPose.Result()
        self.pose = target
        if self.goals[-1] == MOCK_VIEWPOINTS[1][:2]:
            self.revealed_clue = True
        goal_handle.succeed()
        return NavigateToPose.Result()

    def drive(self, goal_handle, target) -> bool:
        """Move the car toward target at drive_speed. False if cancelled on the way."""
        start_x, start_y = self.pose.position.x, self.pose.position.y
        dx, dy = target.position.x - start_x, target.position.y - start_y
        duration = hypot(dx, dy) / self.drive_speed
        heading = atan2(dy, dx)
        began = monotonic()
        while True:
            if goal_handle.is_cancel_requested:
                return False
            fraction = min(1.0, (monotonic() - began) / duration) if duration else 1.0
            self.pose = map_pose(start_x + fraction * dx, start_y + fraction * dy, heading).pose
            if fraction >= 1.0:
                return True
            sleep(DRIVE_STEP_SECONDS)

    def on_premap_start(self, request, response):
        """Stand-in for mapping's premap builder: starts a recording."""
        if self.premapping:
            response.success, response.message = False, "Already recording"
        else:
            self.premapping = True
            self.premap_runs += 1
            response.success = True
            response.message = f"Recording premap {self.premap_runs}"
        return response

    def on_premap_stop(self, request, response):
        """Stand-in for mapping's premap builder: stops and saves the recording."""
        if not self.premapping:
            response.success, response.message = False, "Not recording"
        else:
            self.premapping = False
            response.success = True
            response.message = f"Saved premap {self.premap_runs} to premap/raw_grid.npz"
        return response

    def on_status(self, message):
        """After a reset, carry the car back to the red start zone and hide the star."""
        if self.run_id is not None and message.run_id != self.run_id:
            self.pose = map_pose(0.0, 0.0, 0.0).pose
            self.revealed_clue = False
            self.get_logger().info(f"Run {message.run_id}: car carried back to the red zone")
        self.run_id = message.run_id


def main(args=None):
    rclpy.init(args=args)
    node = MockWorld()
    executor = MultiThreadedExecutor()  # drives block their goal's thread
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        shutdown()
