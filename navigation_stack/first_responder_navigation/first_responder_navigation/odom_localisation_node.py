"""Stand-in for Localisation and Mapping, for car tests before they are integrated.

NOT for the competition. It assumes the car starts at a known pose
(`start_x`, `start_y`, `start_yaw` in the map frame, default the origin) and
trusts odometry (e.g. ZED visual odometry) from there, so the pose drifts.

It publishes what navigation expects from the other modules:
  - TF map -> odom: fixed at the start pose (turn off with publish_tf:=false if
    the ZED wrapper already publishes map -> odom);
  - localization/pose: the odometry pose in the map frame, with a FIXED
    covariance (`xy_std`, `yaw_std`) so the watchdog accepts it;
  - /map (optional): an empty, all-free grid over `map_bounds`, so the global
    costmap has a size. Obstacles then come only from the camera.
"""

import math
from typing import List, Tuple

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from tf2_ros import StaticTransformBroadcaster

Pose2D = Tuple[float, float, float]


def yaw_of(qz: float, qw: float, qx: float = 0.0, qy: float = 0.0) -> float:
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def compose(a: Pose2D, b: Pose2D) -> Pose2D:
    """Pose b (given in frame a) expressed in a's parent frame."""
    ax, ay, at = a
    bx, by, bt = b
    c, s = math.cos(at), math.sin(at)
    t = math.atan2(math.sin(at + bt), math.cos(at + bt))
    return ax + c * bx - s * by, ay + s * bx + c * by, t


def covariance(xy_std: float, yaw_std: float) -> List[float]:
    cov = [0.0] * 36
    cov[0] = cov[7] = xy_std ** 2
    cov[14] = cov[21] = cov[28] = 1e-6
    cov[35] = yaw_std ** 2
    return cov


def empty_grid_size(bounds, resolution: float) -> Tuple[int, int]:
    x0, y0, x1, y1 = bounds
    return max(1, int(round((x1 - x0) / resolution))), max(1, int(round((y1 - y0) / resolution)))


class OdomLocalisation(Node):
    def __init__(self):
        super().__init__("odom_localisation")
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("odom_topic", "/zed/zed_node/odom"),
            ("pose_topic", "localization/pose"),
            ("map_frame", "map"),
            ("odom_frame", "odom"),
            ("start_x", 0.0),
            ("start_y", 0.0),
            ("start_yaw", 0.0),
            ("publish_tf", True),
            ("xy_std", 0.05),
            ("yaw_std", 0.05),
            ("publish_map", True),
            ("map_topic", "/map"),
            # x_min, y_min, x_max, y_max (m). Arena ~9 x 6.4 m, car starting at a corner
            # zone centre (0.75 m from both walls), x along the 9 m side, y to the left;
            # plus 0.5 m spare on every side.
            ("map_bounds", [-1.25, -6.15, 8.75, 1.25]),
            ("map_resolution", 0.05),
        )}
        self.p = p
        self.start = (float(p["start_x"]), float(p["start_y"]), float(p["start_yaw"]))
        self.cov = covariance(float(p["xy_std"]), float(p["yaw_std"]))
        self.count = 0

        if p["publish_tf"]:
            self.tf = StaticTransformBroadcaster(self)
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = p["map_frame"], p["odom_frame"]
            t.transform.translation.x, t.transform.translation.y = self.start[0], self.start[1]
            t.transform.rotation.z = math.sin(self.start[2] / 2)
            t.transform.rotation.w = math.cos(self.start[2] / 2)
            self.tf.sendTransform(t)

        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, p["pose_topic"], 10)
        self.create_subscription(Odometry, p["odom_topic"], self._on_odom, qos_profile_sensor_data)

        if p["publish_map"]:
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.map_pub = self.create_publisher(OccupancyGrid, p["map_topic"], latched)
            self.map_msg = self._empty_map()
            self._send_map()
            self.create_timer(3.0, self._send_map)   # late subscribers (Foxglove via rosbridge)

        self.create_timer(5.0, self._report)
        self.get_logger().warn(
            f"STAND-IN localisation: odometry from {p['odom_topic']}, car assumed to start at "
            f"({self.start[0]:.2f}, {self.start[1]:.2f}, {math.degrees(self.start[2]):.0f} deg) in "
            f"{p['map_frame']}. The pose drifts; not for the competition.")

    def _empty_map(self) -> OccupancyGrid:
        bounds = [float(v) for v in self.p["map_bounds"]]
        res = float(self.p["map_resolution"])
        w, h = empty_grid_size(bounds, res)
        m = OccupancyGrid()
        m.header.frame_id = self.p["map_frame"]
        m.info.resolution = res
        m.info.width, m.info.height = w, h
        m.info.origin.position.x, m.info.origin.position.y = bounds[0], bounds[1]
        m.info.origin.orientation.w = 1.0
        m.data = [0] * (w * h)
        return m

    def _send_map(self) -> None:
        self.map_msg.header.stamp = self.get_clock().now().to_msg()
        self.map_pub.publish(self.map_msg)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        local = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(q.z, q.w, q.x, q.y))
        x, y, yaw = compose(self.start, local)
        out = PoseWithCovarianceStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.p["map_frame"]
        out.pose.pose.position.x, out.pose.pose.position.y = x, y
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        out.pose.covariance = self.cov
        self.pose_pub.publish(out)
        self.count += 1
        self.last = (x, y, yaw)

    def _report(self) -> None:
        if self.count == 0:
            self.get_logger().warn(f"no odometry on {self.p['odom_topic']} yet: the watchdog will keep the car stopped")
        else:
            x, y, yaw = self.last
            self.get_logger().info(f"pose ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg), {self.count / 5.0:.0f} Hz")
            self.count = 0


def main(args=None):
    rclpy.init(args=args)
    node = OdomLocalisation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():  # Foxy has no rclpy.try_shutdown
            rclpy.shutdown()


if __name__ == "__main__":
    main()
