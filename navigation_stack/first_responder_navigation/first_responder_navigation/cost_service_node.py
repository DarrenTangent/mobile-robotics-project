"""Cost Service: answers navigation/estimate_travel_time for the Mission Controller.

Reads the Nav2 global costmap (which already includes inflation and the
keep-out zones) and estimates driving time with travel_time.py. It never
touches the active navigation goal.
"""

import math

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from nav2_msgs.msg import Costmap
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from first_responder_interfaces.srv import EstimateTravelTime

from .travel_time import INVALID_REQUEST, NOT_READY, OK, UNREACHABLE, SpeedModel, TravelTimeEstimator

_STATUS = {OK: EstimateTravelTime.Response.OK,
           NOT_READY: EstimateTravelTime.Response.NOT_READY,
           UNREACHABLE: EstimateTravelTime.Response.UNREACHABLE,
           INVALID_REQUEST: EstimateTravelTime.Response.INVALID_REQUEST}


def pose_to_xyyaw(pose_stamped, frame: str):
    """(x, y, yaw), or None if the pose is malformed or in an unsupported frame."""
    if pose_stamped.header.frame_id.lstrip("/") != frame.lstrip("/"):
        return None
    p, q = pose_stamped.pose.position, pose_stamped.pose.orientation
    vals = (p.x, p.y, q.x, q.y, q.z, q.w)
    if not all(math.isfinite(v) for v in vals):
        return None
    norm = math.sqrt(q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2)
    if abs(norm - 1.0) > 0.01:
        return None
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))
    return p.x, p.y, yaw


class CostService(Node):
    def __init__(self):
        super().__init__("cost_service")
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("global_frame", "map"),
            ("costmap_topic", "global_costmap/costmap_raw"),
            ("max_linear_vel", 0.5),
            ("min_regulated_vel", 0.15),
            ("inscribed_radius", 0.125),
            ("inflation_cost_scaling_factor", 5.0),
            ("cost_scaling_dist", 0.5),
            ("cost_scaling_gain", 1.0),
            ("passable_clearance", 0.2),
            ("minimum_turning_radius", 0.9),
            ("start_escape_radius", 0.3),
            ("time_scale", 1.0),
            ("fixed_overhead_s", 0.0),
            ("cache_size", 8),
            ("approach_length", 0.9),
            ("body_offsets", [0.0, 0.15]),
        )}
        self.frame = p["global_frame"]
        model = SpeedModel(p["max_linear_vel"], p["min_regulated_vel"], p["inscribed_radius"],
                           p["inflation_cost_scaling_factor"], p["cost_scaling_dist"],
                           p["cost_scaling_gain"], p["passable_clearance"])
        self.estimator = TravelTimeEstimator(
            model, p["minimum_turning_radius"], time_scale=p["time_scale"],
            fixed_overhead_s=p["fixed_overhead_s"], start_escape_radius=p["start_escape_radius"],
            cache_size=int(p["cache_size"]), approach_length=p["approach_length"],
            body_offsets=p["body_offsets"])

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Costmap, p["costmap_topic"], self._on_costmap, latched)
        self.create_service(EstimateTravelTime, "navigation/estimate_travel_time", self._on_request)
        self.get_logger().info(f"Cost Service ready ({self.estimator.backend} search), "
                               f"waiting for {p['costmap_topic']}")
        if self.estimator.backend == "python":
            self.get_logger().warn("SciPy not found: searches are much slower (apt install python3-scipy)")

    def _on_costmap(self, msg: Costmap):
        md = msg.metadata
        if msg.header.frame_id.lstrip("/") != self.frame.lstrip("/"):
            self.get_logger().warn(f"costmap frame {msg.header.frame_id!r} != {self.frame!r}; ignored",
                                   throttle_duration_sec=10.0)
            return
        costs = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(md.size_y, md.size_x)
        self.estimator.set_costmap(costs, md.resolution, (md.origin.position.x, md.origin.position.y))

    def _on_request(self, request, response):
        start = pose_to_xyyaw(request.start, self.frame)
        goal = pose_to_xyyaw(request.goal, self.frame)
        if start is None or goal is None:
            status, seconds = INVALID_REQUEST, 0.0
        else:
            status, seconds = self.estimator.estimate(start, goal)
        response.status = _STATUS[status]
        response.travel_time = Duration()
        if status == OK:
            response.travel_time.sec = int(seconds)
            response.travel_time.nanosec = int(round((seconds - int(seconds)) * 1e9)) % 1_000_000_000
        return response


def main(args=None):
    rclpy.init(args=args)
    node = CostService()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():  # Foxy has no rclpy.try_shutdown
            rclpy.shutdown()
