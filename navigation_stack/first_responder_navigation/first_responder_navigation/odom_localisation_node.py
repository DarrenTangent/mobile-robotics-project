"""Stand-in for Localisation and Mapping, for car tests before they are integrated.

NOT for the competition. It assumes the car starts at a known pose
(`start_x`, `start_y`, `start_yaw` in the map frame) and trusts odometry (e.g.
ZED visual odometry) from there, so the pose drifts.

The map frame is Mapping's, fixed to the court (mapping_package/config/arena.yaml,
the shared zone file): origin at the court corner inside the red zone, +x along
the short wall from red to yellow, +y along the long wall from red to green.
The default start is the red zone's centre, (0.38, 0.535), with yaw 0: the car
facing +x, along the short wall towards yellow (zones.start_pose). The real
start heading is given by the organisers on the day: set start_yaw to it, and
start_x/start_y to another zone's centre for another start zone.

The first odometry message counts as the start (`zero_at_start`), so a rerun
works even if the odometry has moved since the ZED started.

If the ZED wrapper already publishes map -> odom (its default publish_map_tf),
use pose_source:=tf: the pose is then read from TF map -> base_link (the ZED's),
nothing is published on TF, and the start is wherever the ZED's map origin is
(reset it at the start mark with the ZED's reset_pos_tracking service).
start_x/start_y/start_yaw are then ignored, so that only matches the court frame
if the start is (0, 0, 0): a test course of its own, not the arena.

It publishes what navigation expects from the other modules:
  - TF map -> odom: fixed, so base_link lands on the start pose at the first
    odometry message (turn off with publish_tf:=false if the ZED wrapper
    already publishes map -> odom; then zero_at_start is ignored);
  - localization/pose: the odometry pose in the map frame, with a FIXED
    covariance (`xy_std`, `yaw_std`) so the watchdog accepts it;
  - /map (optional): a free grid over `map_bounds`, so the global costmap has a
    size, with optional VIRTUAL obstacles (`obstacles`: "x0,y0,x1,y1; ..." boxes in
    the map frame). Navigation plans and drives round them although the floor is
    empty, so the real car can be tested on a simulated course. They are also
    published as red boxes on `virtual_obstacles` (MarkerArray) for Foxglove.
    Real obstacles come only from the camera.
"""

import math
from typing import List, Optional, Tuple

import rclpy
import rclpy.time
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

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


def inverse(a: Pose2D) -> Pose2D:
    """Inverse of a 2D pose: compose(inverse(a), a) == (0, 0, 0)."""
    x, y, t = a
    c, s = math.cos(t), math.sin(t)
    return -(c * x + s * y), -(-s * x + c * y), -t


def base_from_camera(camera: Pose2D, camera_x: float) -> Pose2D:
    """Pose of base_link (rear axle centre) from the odometry pose of a camera mounted
    `camera_x` m ahead of it, facing forward."""
    return compose(camera, (-camera_x, 0.0, 0.0))


def covariance(xy_std: float, yaw_std: float) -> List[float]:
    cov = [0.0] * 36
    cov[0] = cov[7] = xy_std ** 2
    cov[14] = cov[21] = cov[28] = 1e-6
    cov[35] = yaw_std ** 2
    return cov


def map_from_odom(start: Pose2D, odom_at_start: Pose2D) -> Pose2D:
    """map -> odom so that the car's odometry pose at the start lands on `start`."""
    return compose(start, inverse(odom_at_start))


def parse_boxes(text: str) -> List[Tuple[float, float, float, float]]:
    """ "x0,y0,x1,y1; x0,y0,x1,y1" -> [(x_min, y_min, x_max, y_max), ...] """
    boxes = []
    for part in text.replace("|", ";").split(";"):
        if not part.strip():
            continue
        v = [float(t) for t in part.split(",")]
        if len(v) != 4:
            raise ValueError(f"obstacle '{part.strip()}' needs 4 numbers: x0,y0,x1,y1")
        boxes.append((min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])))
    return boxes


def grid_with_boxes(bounds, resolution: float, boxes) -> List[int]:
    """Row-major OccupancyGrid data: 0 free, 100 inside any box (cells whose centre is inside)."""
    w, h = empty_grid_size(bounds, resolution)
    data = [0] * (w * h)
    for x0, y0, x1, y1 in boxes:
        c0 = max(0, int(math.ceil((x0 - bounds[0]) / resolution - 0.5)))
        c1 = min(w - 1, int(math.floor((x1 - bounds[0]) / resolution - 0.5)))
        r0 = max(0, int(math.ceil((y0 - bounds[1]) / resolution - 0.5)))
        r1 = min(h - 1, int(math.floor((y1 - bounds[1]) / resolution - 0.5)))
        for r in range(r0, r1 + 1):
            data[r * w + c0:r * w + c1 + 1] = [100] * max(0, c1 - c0 + 1)
    return data


def empty_grid_size(bounds, resolution: float) -> Tuple[int, int]:
    x0, y0, x1, y1 = bounds
    return max(1, int(round((x1 - x0) / resolution))), max(1, int(round((y1 - y0) / resolution)))


class OdomLocalisation(Node):
    def __init__(self):
        super().__init__("odom_localisation")
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("pose_source", "odom"),   # "odom": odometry + our map -> odom;  "tf": the ZED's map -> base_link
            ("base_frame", "base_link"),
            ("odom_topic", "/zed/zed_node/odom"),
            ("pose_topic", "localization/pose"),
            ("map_frame", "map"),
            ("odom_frame", "odom"),
            # Red zone centre in Mapping's frame, facing +x (towards yellow). TBD: the start
            # heading the organisers give on the day.
            ("start_x", 0.38),
            ("start_y", 0.535),
            ("start_yaw", 0.0),
            ("publish_tf", True),
            # odom -> base_link from the odometry messages, for a ZED launched with
            # publish_tf:=false (Perception's launch). camera_x: the odometry's child frame
            # (the camera) is this far ahead of base_link; base_link -> camera itself must
            # come from elsewhere (robot_test publishes it as a static transform).
            ("publish_odom_tf", False),
            ("camera_x", 0.0),
            ("zero_at_start", True),
            ("xy_std", 0.05),
            ("yaw_std", 0.05),
            ("publish_map", True),
            ("map_topic", "/map"),
            # x_min, y_min, x_max, y_max (m). The 6.38 x 9.72 m court in Mapping's frame
            # (origin at the red corner), plus 0.5 m spare on every side.
            ("map_bounds", [-0.5, -0.5, 6.88, 10.22]),
            ("map_resolution", 0.05),
            ("obstacles", ""),        # virtual boxes "x0,y0,x1,y1; ..." (m, map frame)
        )}
        self.p = p
        self.boxes = parse_boxes(str(p["obstacles"]))
        self.start = (float(p["start_x"]), float(p["start_y"]), float(p["start_yaw"]))
        self.cov = covariance(float(p["xy_std"]), float(p["yaw_std"]))
        self.count = 0

        self.from_tf = p["pose_source"] == "tf"
        if p["pose_source"] not in ("odom", "tf"):
            raise ValueError("pose_source must be 'odom' or 'tf'")
        if self.from_tf and any(abs(v) > 1e-9 for v in self.start):
            self.get_logger().warn(
                f"pose_source:=tf ignores the start pose {self.start}: (0, 0, 0) is wherever the "
                "ZED's map origin is, not Mapping's court frame")
        self.tf = StaticTransformBroadcaster(self) if p["publish_tf"] and not self.from_tf else None
        self.map_from_odom: Optional[Pose2D] = None   # set at the first odometry message
        self.odom_tf = TransformBroadcaster(self) if p["publish_odom_tf"] and not self.from_tf else None
        self.camera_x = float(p["camera_x"])

        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, p["pose_topic"], 10)
        if self.from_tf:
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_timer(0.05, self._from_tf)
        else:
            self.create_subscription(Odometry, p["odom_topic"], self._on_odom, qos_profile_sensor_data)

        if p["publish_map"]:
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.map_pub = self.create_publisher(OccupancyGrid, p["map_topic"], latched)
            self.map_msg = self._empty_map()
            self.marker_pub = self.create_publisher(MarkerArray, "virtual_obstacles", latched)
            self._send_map()
            self.create_timer(3.0, self._send_map)   # late subscribers (Foxglove via rosbridge)

        self.create_timer(5.0, self._report)
        source = (f"TF {p['map_frame']} -> {p['base_frame']} (the ZED's)" if self.from_tf
                  else f"odometry from {p['odom_topic']}")
        self.get_logger().warn(
            f"STAND-IN localisation: {source}, car assumed to start at "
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
        m.data = grid_with_boxes(bounds, res, self.boxes)
        if self.boxes:
            self.get_logger().info(f"{len(self.boxes)} virtual obstacle(s) in the map: {self.boxes}")
        return m

    def _markers(self) -> MarkerArray:
        out = MarkerArray()
        for i, (x0, y0, x1, y1) in enumerate(self.boxes):
            mk = Marker()
            mk.header.frame_id = self.p["map_frame"]
            mk.header.stamp = self.get_clock().now().to_msg()
            mk.ns, mk.id, mk.type, mk.action = "virtual_obstacles", i, Marker.CUBE, Marker.ADD
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = (x0 + x1) / 2, (y0 + y1) / 2, 0.15
            mk.pose.orientation.w = 1.0
            mk.scale.x, mk.scale.y, mk.scale.z = x1 - x0, y1 - y0, 0.3
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.9, 0.1, 0.1, 0.7
            out.markers.append(mk)
        return out

    def _send_map(self) -> None:
        self.map_msg.header.stamp = self.get_clock().now().to_msg()
        self.map_pub.publish(self.map_msg)
        if self.boxes:
            self.marker_pub.publish(self._markers())

    def _send_tf(self, pose: Pose2D) -> None:
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = self.p["map_frame"], self.p["odom_frame"]
        t.transform.translation.x, t.transform.translation.y = pose[0], pose[1]
        t.transform.rotation.z, t.transform.rotation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
        self.tf.sendTransform(t)

    def _from_tf(self) -> None:
        try:
            t = self.tf_buffer.lookup_transform(self.p["map_frame"], self.p["base_frame"], rclpy.time.Time())
        except Exception:  # not there yet: no pose, so the watchdog keeps the car stopped
            return
        q = t.transform.rotation
        if self.map_from_odom is None:
            self.map_from_odom = (0.0, 0.0, 0.0)
            self.get_logger().info("start fixed: using the ZED's map frame as it is")
        self._publish(t.header.stamp, t.transform.translation.x, t.transform.translation.y,
                      yaw_of(q.z, q.w, q.x, q.y))

    def _publish(self, stamp, x: float, y: float, yaw: float) -> None:
        out = PoseWithCovarianceStamped()
        out.header.stamp = stamp
        out.header.frame_id = self.p["map_frame"]
        out.pose.pose.position.x, out.pose.pose.position.y = x, y
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        out.pose.covariance = self.cov
        self.pose_pub.publish(out)
        self.count += 1
        self.last = (x, y, yaw)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        local = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(q.z, q.w, q.x, q.y))
        local = base_from_camera(local, self.camera_x)   # odometry tracks the camera, not the axle
        if self.odom_tf is not None:
            t = TransformStamped()
            t.header.stamp = msg.header.stamp
            t.header.frame_id, t.child_frame_id = self.p["odom_frame"], self.p["base_frame"]
            t.transform.translation.x, t.transform.translation.y = local[0], local[1]
            t.transform.rotation.z, t.transform.rotation.w = math.sin(local[2] / 2), math.cos(local[2] / 2)
            self.odom_tf.sendTransform(t)
        if self.map_from_odom is None:
            zero = self.p["zero_at_start"] and self.tf is not None
            self.map_from_odom = map_from_odom(self.start, local if zero else (0.0, 0.0, 0.0))
            if self.tf is not None:
                self._send_tf(self.map_from_odom)
            self.get_logger().info(f"start fixed: odometry ({local[0]:.2f}, {local[1]:.2f}) is the start pose"
                                   if zero else "odometry origin is the start pose")
        x, y, yaw = compose(self.map_from_odom, local)
        self._publish(msg.header.stamp, x, y, yaw)

    def _report(self) -> None:
        if self.count == 0:
            what = (f"TF {self.p['map_frame']} -> {self.p['base_frame']}" if self.from_tf
                    else f"odometry on {self.p['odom_topic']}")
            self.get_logger().warn(f"no {what} yet: the watchdog will keep the car stopped")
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
