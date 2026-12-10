"""Let the operator drive and acknowledge Mission Control goals in an RC practice run."""

from math import hypot
from time import monotonic

import rclpy
from first_responder_interfaces.msg import MissionStatus
from first_responder_interfaces.srv import EstimateTravelTime
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.node import Node
from rclpy.task import Future
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from .controller import STATUS_QOS, shutdown


class RcNavigation(Node):
    def __init__(self):
        super().__init__("rc_navigation")
        self.goal = None
        self.result = None
        self.status = None
        self.status_time = None
        self.permission = self.create_publisher(Bool, "manual_control", 1)
        self.create_subscription(MissionStatus, "mission/status", self.on_status, STATUS_QOS)
        self.create_service(EstimateTravelTime, "estimate_travel_time", self.estimate)
        self.create_service(SetBool, "finish_goal", self.finish_goal)
        self.server = ActionServer(
            self, NavigateToPose, "navigate_to_pose", self.execute,
            goal_callback=self.check_goal, handle_accepted_callback=self.accept,
            cancel_callback=lambda handle: CancelResponse.ACCEPT,
        )
        self.create_timer(0.2, self.tick)

    def check_goal(self, request):
        if self.goal is not None or request.pose.header.frame_id != "map":
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def accept(self, handle):
        self.goal = handle
        self.result = Future()
        point = handle.request.pose.pose.position
        self.get_logger().info(f"Drive to map ({point.x:.2f}, {point.y:.2f}) m, then confirm arrival")
        handle.execute()

    async def execute(self, handle):
        reached = await self.result
        if handle.is_cancel_requested:
            handle.canceled()
        elif reached:
            handle.succeed()
        else:
            handle.abort()
        self.goal = self.result = None
        return NavigateToPose.Result()

    def finish_goal(self, request, response):
        if self.goal is None or self.result.done() or self.goal.is_cancel_requested:
            response.message = "No active RC goal"
        else:
            self.result.set_result(request.data)
            self.permission.publish(Bool(data=False))
            response.success = True
            response.message = "Arrival confirmed" if request.data else "Goal marked failed"
        return response

    def on_status(self, status):
        self.status = status
        self.status_time = monotonic()
        self.tick()

    def tick(self):
        fresh = self.status_time is not None and monotonic() - self.status_time < 1.0
        active = self.goal is not None and not self.result.done()
        if active and (self.goal.is_cancel_requested or not fresh):
            self.result.set_result(False)
            active = False
        manual = fresh and (
            self.status.state == MissionStatus.PREMAPPING or
            (active and self.status.state == MissionStatus.RUNNING and
             self.status.goal_outstanding and self.status.pose_ready)
        )
        self.permission.publish(Bool(data=manual))

    @staticmethod
    def estimate(request, response):
        # Straight-line time at a nominal 1 m/s is only for the controller's goal ranking.
        start, end = request.start.pose.position, request.goal.pose.position
        ns = round(hypot(end.x - start.x, end.y - start.y) * 1e9)
        response.travel_time.sec, response.travel_time.nanosec = divmod(ns, 10**9)
        response.status = EstimateTravelTime.Response.OK
        return response


def main(args=None):
    rclpy.init(args=args)
    node = RcNavigation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        shutdown()
