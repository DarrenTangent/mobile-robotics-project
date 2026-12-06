"""Localisation watchdog: the last gate before commands reach the car.

Passes Collision Monitor output to the car only while the localisation pose is
fresh and confident and the camera point cloud is fresh. Otherwise it sends
zero velocity, so the car stops instead of driving blind or on a bad pose;
Nav2's progress checker then fails the goal back to the Mission Controller.
It also sends zero if commands stop arriving mid-drive, because the car driver
holds the last command. The decision logic is in gate.py.
"""

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2

from .gate import Gate, GateSettings


class LocalisationWatchdog(Node):
    def __init__(self):
        super().__init__("localisation_watchdog")
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("pose_topic", "localization/pose"),
            ("cloud_topic", "/zed/zed_node/point_cloud/cloud_registered"),
            ("cmd_in_topic", "cmd_vel_safe"),
            ("cmd_out_topic", "cmd_vel"),
            ("max_xy_std", 0.15),
            ("max_yaw_std", 0.20),
            ("pose_timeout", 1.0),
            ("cloud_timeout", 1.0),
            ("cmd_timeout", 0.5),
            ("stop_rate", 10.0),
        )}
        self.gate = Gate(GateSettings(p["max_xy_std"], p["max_yaw_std"], p["pose_timeout"],
                                      p["cloud_timeout"], p["cmd_timeout"]))
        self.reported = None

        pose_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(PoseWithCovarianceStamped, p["pose_topic"], self._on_pose, pose_qos)
        if p["cloud_timeout"] > 0:
            # raw=True: only the arrival matters, so skip deserialising a large cloud.
            self.create_subscription(PointCloud2, p["cloud_topic"], self._on_cloud, qos_profile_sensor_data,
                                     raw=True)
        self.create_subscription(Twist, p["cmd_in_topic"], self._on_cmd, 10)
        self.pub = self.create_publisher(Twist, p["cmd_out_topic"], 10)
        self.create_timer(1.0 / p["stop_rate"], self._on_timer)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pose(self, msg: PoseWithCovarianceStamped):
        self.gate.on_pose(self._now(), list(msg.pose.covariance))

    def _on_cloud(self, _raw):
        self.gate.on_cloud(self._now())

    def _on_cmd(self, msg: Twist):
        now = self._now()
        out = self.gate.on_cmd(now, (msg.linear.x, msg.angular.z))
        self._report(now)
        self._send(out, msg)

    def _on_timer(self):
        now = self._now()
        self._report(now)
        out = self.gate.on_tick(now)
        if out is not None:
            self._send(out)

    def _send(self, out, original: Twist | None = None):
        if original is not None and out == (original.linear.x, original.angular.z):
            self.pub.publish(original)
            return
        msg = Twist()
        msg.linear.x, msg.angular.z = float(out[0]), float(out[1])
        self.pub.publish(msg)

    def _report(self, now):
        problem = self.gate.problem(now)
        if problem != self.reported:
            if problem:
                self.get_logger().warn(f"stopping the car: {problem}")
            else:
                self.get_logger().info("localisation and camera healthy, passing commands")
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
