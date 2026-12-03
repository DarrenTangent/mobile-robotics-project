from math import hypot

import rclpy
from first_responder_interfaces.msg import ExitClue, StandeeDetection
from first_responder_interfaces.srv import EstimateTravelTime
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionServer
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Header

from .zones import map_pose

MOCK_VIEWPOINTS = [(1.0, 1.0, 0.0), (3.0, 2.0, 0.5)]
MOCK_EXIT = [6.0, 8.0, 0.0]
MOCK_ZONE_BOUNDS = {
    "red_zone_bounds": [-0.75, -0.75, 0.75, 0.75],
    "blue_zone_bounds": [5.25, 7.25, 6.75, 8.75],
    "green_zone_bounds": [5.25, -0.75, 6.75, 0.75],
    "yellow_zone_bounds": [-0.75, 7.25, 0.75, 8.75],
}


class MockWorld(Node):
    def __init__(self, **kwargs):
        super().__init__("mock_world", **kwargs)
        self.pose = map_pose(0.0, 0.0, 0.0).pose
        self.goals = []
        self.estimates = []
        self.revealed_clue = False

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
        self.navigation = ActionServer(self, NavigateToPose, "navigate_to_pose", self.on_goal)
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
            duration = round(hypot(goal.x - start.x, goal.y - start.y) * 1e9)
            response.travel_time.sec, response.travel_time.nanosec = divmod(duration, 10**9)
        return response

    def on_goal(self, goal_handle):
        self.pose = goal_handle.request.pose.pose
        self.goals.append((self.pose.position.x, self.pose.position.y))
        if self.goals[-1] == MOCK_VIEWPOINTS[1][:2]:
            self.revealed_clue = True
        goal_handle.succeed()
        return NavigateToPose.Result()


def main(args=None):
    rclpy.init(args=args)
    node = MockWorld()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
