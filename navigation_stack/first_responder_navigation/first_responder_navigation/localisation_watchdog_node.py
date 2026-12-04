"""Localisation watchdog: the last gate before commands reach the car.

Passes Collision Monitor output to the car only while the localisation pose
is fresh and its covariance is small. Otherwise it sends zero velocity, so
the car stops instead of driving on a bad pose; Nav2's progress checker then
fails the goal back to the Mission Controller.
"""

import math

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


def pose_health(cov, max_xy_std: float, max_yaw_std: float) -> str | None:
    """None if healthy, else the reason. cov: row-major 6x6 (x, y, z, roll, pitch, yaw)."""
    if len(cov) != 36 or not all(math.isfinite(c) for c in cov):
        return "covariance malformed"
    xy_std = math.sqrt(max(cov[0], cov[7], 0.0))
    yaw_std = math.sqrt(max(cov[35], 0.0))
    if xy_std > max_xy_std:
        return f"xy std {xy_std:.2f} m > {max_xy_std} m"
    if yaw_std > max_yaw_std:
        return f"yaw std {yaw_std:.2f} rad > {max_yaw_std} rad"
    return None


class LocalisationWatchdog(Node):
    def __init__(self):
        super().__init__("localisation_watchdog")
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("pose_topic", "localization/pose"),
            ("cmd_in_topic", "cmd_vel_safe"),
            ("cmd_out_topic", "cmd_vel"),
            ("max_xy_std", 0.15),
            ("max_yaw_std", 0.20),
            ("pose_timeout", 1.0),
            ("stop_rate", 10.0),
        )}
        self.max_xy, self.max_yaw = p["max_xy_std"], p["max_yaw_std"]
        self.timeout = p["pose_timeout"]
        self.last_pose_time = None
        self.pose_problem = "no pose received yet"
        self.reported = None

        pose_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(PoseWithCovarianceStamped, p["pose_topic"], self._on_pose, pose_qos)
        self.create_subscription(Twist, p["cmd_in_topic"], self._on_cmd, 10)
        self.pub = self.create_publisher(Twist, p["cmd_out_topic"], 10)
        self.create_timer(1.0 / p["stop_rate"], self._on_timer)

    def _problem(self):
        if self.last_pose_time is None:
            return self.pose_problem
        age = (self.get_clock().now() - self.last_pose_time).nanoseconds * 1e-9
        if age > self.timeout:
            return f"pose is {age:.1f} s old"
        return self.pose_problem

    def _on_pose(self, msg: PoseWithCovarianceStamped):
        self.last_pose_time = self.get_clock().now()
        self.pose_problem = pose_health(list(msg.pose.covariance), self.max_xy, self.max_yaw)

    def _on_cmd(self, msg: Twist):
        problem = self._problem()
        self._report(problem)
        self.pub.publish(Twist() if problem else msg)

    def _on_timer(self):
        problem = self._problem()
        self._report(problem)
        if problem:
            self.pub.publish(Twist())

    def _report(self, problem):
        if problem != self.reported:
            if problem:
                self.get_logger().warn(f"localisation unhealthy, stopping the car: {problem}")
            else:
                self.get_logger().info("localisation healthy, passing commands")
            self.reported = problem


def main(args=None):
    rclpy.init(args=args)
    node = LocalisationWatchdog()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
