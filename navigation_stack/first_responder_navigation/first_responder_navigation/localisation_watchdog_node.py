"""Localisation watchdog: the last gate before commands reach the car.

Passes commands to the car only while the localisation pose is fresh and
confident and the camera point cloud is fresh. Otherwise it sends zero velocity,
so the car stops instead of driving blind or on a bad pose; Nav2's progress
checker then fails the goal back to the Mission Controller. It also sends zero
if commands stop arriving mid-drive, because the car driver holds the last
command.

On Foxy (no velocity_smoother, no collision_monitor) it also smooths the
commands and stops for points inside the stop box (parameters `smooth`,
`stop_box_enabled`). The decision logic is in gate.py. Runs on Foxy and Humble.
"""

from typing import Optional

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2

from .gate import Gate, GateSettings, cloud_xyz, count_in_box, quaternion_matrix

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
            ("stop_rate", 20.0),
            ("smooth", False),
            ("max_velocity", 0.0),
            ("max_accel", 0.0),
            ("max_decel", 0.0),
            ("stop_box_enabled", False),
            ("stop_box", [0.0]),
            ("stop_max_points", 3),
            ("stop_min_height", 0.05),
            ("stop_max_height", 1.5),
            ("cloud_stride", 4),
            ("base_frame", "base_link"),
        )}
        stop_box = list(p["stop_box"]) if p["stop_box_enabled"] else []
        if p["stop_box_enabled"] and len(stop_box) < 6:
            raise ValueError("stop_box_enabled needs stop_box with at least 3 points")
        self.gate = Gate(GateSettings(
            p["max_xy_std"], p["max_yaw_std"], p["pose_timeout"], p["cloud_timeout"], p["cmd_timeout"],
            max_velocity=p["max_velocity"] if p["smooth"] else 0.0,
            max_accel=p["max_accel"] if p["smooth"] else 0.0,
            max_decel=p["max_decel"] if p["smooth"] else 0.0,
            stop_box=stop_box, stop_max_points=p["stop_max_points"],
            stop_min_height=p["stop_min_height"], stop_max_height=p["stop_max_height"]))
        self.stride = p["cloud_stride"]
        self.base_frame = p["base_frame"]
        self.reported = None
        self.tf_buffer = None
        if stop_box:
            from tf2_ros import Buffer, TransformListener  # only needed for the stop box
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
        if stop_box and p["cloud_timeout"] <= 0:
            raise ValueError("the stop box needs the camera check (cloud_timeout > 0)")

        pose_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(PoseWithCovarianceStamped, p["pose_topic"], self._on_pose, pose_qos)
        if p["cloud_timeout"] > 0:
            # Without the stop box only the arrival matters, so skip deserialising a large cloud.
            self.create_subscription(PointCloud2, p["cloud_topic"], self._on_cloud, qos_profile_sensor_data,
                                     raw=not stop_box)
        self.create_subscription(Twist, p["cmd_in_topic"], self._on_cmd, 10)
        self.pub = self.create_publisher(Twist, p["cmd_out_topic"], 10)
        self.create_timer(1.0 / p["stop_rate"], self._on_timer)
        self.get_logger().info(
            f"smoothing {'on' if self.gate.smoothing else 'off'}, stop box {'on' if stop_box else 'off'}")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pose(self, msg: PoseWithCovarianceStamped):
        self.gate.on_pose(self._now(), list(msg.pose.covariance))

    def _on_cloud(self, msg):
        if self.tf_buffer is None:
            self.gate.on_cloud(self._now())
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, msg.header.frame_id, Time())
            pts = cloud_xyz(msg, self.stride)
        except Exception as e:  # no TF or bad cloud: don't refresh, so the gate stops once it is stale
            self.get_logger().warn(f"cannot use the point cloud: {e}", throttle_duration_sec=2.0)
            return
        t = tf.transform
        pts = pts @ quaternion_matrix(t.rotation).T + [t.translation.x, t.translation.y, t.translation.z]
        self.gate.on_cloud(self._now(), count_in_box(pts, self.gate.s))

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

    def _send(self, out, original: Optional[Twist] = None):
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
        if rclpy.ok():  # Foxy has no rclpy.try_shutdown
            rclpy.shutdown()
