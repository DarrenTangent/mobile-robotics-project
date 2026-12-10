"""Stand-in world node: everything the navigation stack needs from other teams.

Stands in for         Publishes
Mapping               /map (transient local), exploration/viewpoints
Localisation          TF map -> odom -> base_link, localization/pose, odom
ZED camera            point cloud (base_link frame, forward 110 deg, 3 m)
Perception            perception/exit_clue, perception/standee_detections
Car driver            subscribes to the command topic and moves like a car

It also referees: it counts bumps (sim/bumps). Zones are passable (2026-12-10): the
run ends when Mission Control finishes with the whole car inside the zone it took as
the exit; the referee then says whether that was the right exit. Without Mission
Control (mock_mission), the run ends when the car stops wholly inside the real exit.
Use it only for testing; never launch it with the real car.

Integration mode (world_map:=<prior_map.yaml>): the world is a Mapping prior map
(obstacles from its occupied cells, standees placed on them), and /map and
exploration/viewpoints are left to Mapping's real nodes. start_zone:=<colour>
starts the car at that zone's centre, facing the court centre.
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseWithCovarianceStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header, UInt32
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from first_responder_interfaces.msg import ExitClue, MissionStatus, StandeeDetection

from .map_world import arena_from_map, load_map_yaml, start_pose_in
from .sim_core import (COLOURS, CarState, CloudModel, Vehicle, collides, generate_arena, in_view, occupancy,
                       rect_center, step_car, viewpoints, whole_car_in)

CLUE = {"red": ExitClue.RED, "blue": ExitClue.BLUE, "green": ExitClue.GREEN, "yellow": ExitClue.YELLOW}
CLASS = {"SAFE": StandeeDetection.SAFE, "INJURED": StandeeDetection.INJURED,
         "HOSTAGE": StandeeDetection.HOSTAGE, "THREAT": StandeeDetection.THREAT}
NAN4 = [float("nan")] * 4


def quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def xyz_cloud(header, pts) -> PointCloud2:
    """Unorganised float32 x, y, z cloud. (sensor_msgs_py does not exist on Foxy.)"""
    data = np.asarray(pts, dtype="<f4").reshape(-1, 3)
    msg = PointCloud2(header=header, height=1, width=len(data), is_bigendian=False, is_dense=True,
                      point_step=12, row_step=12 * len(data))
    msg.fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                  for k, n in enumerate("xyz")]
    msg.data = data.tobytes()
    return msg


class SimWorld(Node):
    def __init__(self):
        super().__init__("sim_world")
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("seed", -1),
            ("start_pose", [0.0, 0.0, 0.0]),
            ("start_zone", ""),        # overrides start_pose: that zone's centre, facing the court centre
            ("world_map", ""),         # Mapping prior map YAML: integration mode
            ("map_frame", "map"), ("odom_frame", "odom"), ("base_frame", "base_link"),
            ("cmd_topic", "cmd_vel"), ("odom_topic", "odom"), ("pose_topic", "localization/pose"),
            ("cloud_topic", "/zed/zed_node/point_cloud/cloud_registered"), ("map_topic", "/map"),
            ("length", 0.45), ("width", 0.30), ("base_link_to_center", 0.15), ("minimum_turning_radius", 0.9),
            ("max_linear_vel", 0.5), ("max_accel", 0.5), ("max_decel", 0.8), ("backup_speed", 0.05),
            ("physics_rate", 50.0), ("cloud_rate", 10.0), ("pose_rate", 10.0), ("perception_rate", 2.0),
            ("clue_range", 2.0), ("detection_range", 3.0),
            *((f"{c}_zone_bounds", NAN4) for c in COLOURS),
        )}
        self.p = p
        zones = {c: tuple(p[f"{c}_zone_bounds"]) for c in COLOURS}
        if any(not all(math.isfinite(v) for v in b) for b in zones.values()):
            raise ValueError("load the shared zone file (arena_zones.yaml) into sim_world")
        self.car = Vehicle(p["length"], p["width"], p["base_link_to_center"], p["minimum_turning_radius"],
                           p["max_linear_vel"], p["max_accel"], p["max_decel"], p["backup_speed"])
        if p["start_zone"]:
            if p["start_zone"] not in zones:
                raise ValueError(f"start_zone must be one of {sorted(zones)}")
            sx, sy, syaw = start_pose_in(zones, p["start_zone"])
        else:
            sx, sy, syaw = p["start_pose"]
        start = next((c for c, b in zones.items() if b[0] <= sx <= b[2] and b[1] <= sy <= b[3]), None)
        if start is None:
            raise ValueError("start_pose must be inside a zone")
        seed = None if p["seed"] < 0 else int(p["seed"])
        self.from_mapping = bool(p["world_map"])
        if self.from_mapping:
            values, res, origin = load_map_yaml(p["world_map"])
            self.arena = arena_from_map(values, res, origin, zones, start, seed=seed)
        else:
            self.arena = generate_arena(zones, start, seed=seed)
        self.state = CarState(sx, sy, syaw, 0.0)
        self.cloud = CloudModel(self.arena)
        self.cmd, self.cmd_time = (0.0, 0.0), None
        self.bumps, self.touching, self.finished = 0, False, None
        self.seen_star = False
        self.mission_seen = False   # Mission Control's status seen: it decides when the run ends

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        volatile = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        # In integration mode Mapping's nodes own /map and exploration/viewpoints.
        self.map_pub = None if self.from_mapping else self.create_publisher(OccupancyGrid, p["map_topic"], latched)
        self.vp_pub = None if self.from_mapping else self.create_publisher(PoseArray, "exploration/viewpoints", latched)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, p["pose_topic"], volatile)
        self.odom_pub = self.create_publisher(Odometry, p["odom_topic"], 10)
        self.cloud_pub = self.create_publisher(PointCloud2, p["cloud_topic"], qos_profile_sensor_data)
        self.clue_pub = self.create_publisher(ExitClue, "perception/exit_clue", volatile)
        self.det_pub = self.create_publisher(StandeeDetection, "perception/standee_detections", volatile)
        self.bump_pub = self.create_publisher(UInt32, "sim/bumps", latched)
        self.truth_pub = self.create_publisher(MarkerArray, "sim/truth_markers", latched)  # display only
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.create_subscription(Twist, p["cmd_topic"], self._on_cmd, 10)
        status_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(MissionStatus, "mission/status", self._on_status, status_qos)
        self.zones_visited = set()

        self._publish_static()
        self.create_timer(1.0 / p["physics_rate"], self._physics)
        self.create_timer(1.0 / p["cloud_rate"], self._publish_cloud)
        self.create_timer(1.0 / p["pose_rate"], self._publish_pose)
        self.create_timer(1.0 / p["perception_rate"], self._perceive)
        self.create_timer(2.0, self._publish_truth)  # resend for late, non-latched viewers (rosbridge)
        self.create_timer(3.0, self._republish_static)

        a = self.arena
        self.get_logger().info(
            f"arena seed={p['seed']}: {len(a.obstacles)} obstacles, {len(a.standees)} standees, "
            f"start {a.start_zone}, star on standee at {tuple(round(v, 2) for v in rect_center(a.standees[a.star]))} "
            f"-> exit {a.exit_colour}")

    # ------------------------------------------------------------------ helpers
    def _header(self, frame):
        return Header(frame_id=frame, stamp=self.get_clock().now().to_msg())

    def _pose_msg(self, pose) -> Pose:
        m = Pose()
        m.position.x, m.position.y = float(pose[0]), float(pose[1])
        m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w = quat(pose[2])
        return m

    # ------------------------------------------------------------------ publishers
    def _republish_static(self):
        """Same /map and viewpoints again (unchanged content: Nav2 and the Cost Service keep their
        caches), for viewers that subscribe late without latching (rosbridge / Foxglove)."""
        if self.map_pub is not None:
            self.map_pub.publish(self.map_msg)
            self.vp_pub.publish(self.vp_msg)

    def _publish_truth(self):
        """The simulated arena's answer key, for Foxglove/RViz: obstacles, standees, the star."""
        a, out = self.arena, MarkerArray()

        def box(ns, i, rect, rgba, height, text=""):
            x0, y0, x1, y1 = rect
            m = Marker(header=self._header(self.p["map_frame"]), ns=ns, id=i, action=Marker.ADD,
                       type=Marker.TEXT_VIEW_FACING if text else Marker.CUBE)
            m.pose.position.x, m.pose.position.y = (x0 + x1) / 2, (y0 + y1) / 2
            m.pose.position.z = height + 0.25 if text else height / 2
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = (0.15, 0.15, 0.15) if text else (x1 - x0, y1 - y0, height)
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            m.text = text
            return m

        for i, r in enumerate(a.obstacles):
            out.markers.append(box("obstacles", i, r, (0.5, 0.5, 0.5, 0.8), 0.3))
        for i, r in enumerate(a.standees):
            star = i == a.star
            rgba = (1.0, 0.8, 0.0, 1.0) if star else (1.0, 0.5, 0.1, 0.9)
            out.markers.append(box("standees", i, r, rgba, 0.5))
            label = f"STAR -> {a.exit_colour}" if star else a.standee_classes[i]
            out.markers.append(box("standee_labels", i, r, (1.0, 1.0, 1.0, 1.0), 0.5, label))
        self.truth_pub.publish(out)

    def _publish_static(self):
        if self.map_pub is None:
            self.get_logger().info(f"world from Mapping's map {self.p['world_map']}: "
                                   "/map and exploration/viewpoints come from Mapping")
            self._publish_truth()
            self.bump_pub.publish(UInt32(data=0))
            return
        grid, ox, oy = occupancy(self.arena, 0.05)
        m = OccupancyGrid(header=self._header(self.p["map_frame"]))
        m.info.map_load_time = m.header.stamp
        m.info.resolution = 0.05
        m.info.height, m.info.width = grid.shape
        m.info.origin.position.x, m.info.origin.position.y = ox, oy
        m.info.origin.orientation.w = 1.0
        m.data = grid.ravel().tolist()
        self.map_pub.publish(m)
        self.map_msg = m

        vps = viewpoints(self.arena, self.car)
        self.vp_msg = PoseArray(header=self._header(self.p["map_frame"]), poses=[self._pose_msg(v) for v in vps])
        self.vp_pub.publish(self.vp_msg)
        self.get_logger().info(f"published /map and {len(vps)} viewpoints")
        self._publish_truth()

        # map -> odom (identity: perfect localisation) goes out with every pose on /tf, not once on
        # /tf_static, so viewers that join late through rosbridge (Foxglove) still get it.
        self.bump_pub.publish(UInt32(data=0))

    def _publish_pose(self):
        m = PoseWithCovarianceStamped(header=self._header(self.p["map_frame"]))
        m.pose.pose = self._pose_msg(self.state.pose)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.02 ** 2
        cov[35] = 0.03 ** 2
        m.pose.covariance = cov
        self.pose_pub.publish(m)

    def _publish_cloud(self):
        pts = self.cloud.points(self.state.pose)
        self.cloud_pub.publish(xyz_cloud(self._header(self.p["base_frame"]), pts))

    def _perceive(self):
        pose = self.state.pose
        for i, (rect, cls) in enumerate(zip(self.arena.standees, self.arena.standee_classes)):
            c = rect_center(rect)
            if not in_view(pose, c, max_range=self.p["detection_range"]):
                continue
            d = StandeeDetection(header=self._header(self.p["map_frame"]), x=c[0], y=c[1], target_class=CLASS[cls])
            self.det_pub.publish(d)
            if i == self.arena.star and in_view(pose, c, max_range=self.p["clue_range"]):
                if not self.seen_star:
                    self.get_logger().info(f"star seen: exit is {self.arena.exit_colour}")
                    self.seen_star = True
                self.clue_pub.publish(ExitClue(stamp=d.header.stamp, color=CLUE[self.arena.exit_colour]))

    # ------------------------------------------------------------------ physics
    def _on_cmd(self, msg: Twist):
        self.cmd = (msg.linear.x, msg.angular.z)
        self.cmd_time = self.get_clock().now()

    def _physics(self):
        dt = 1.0 / self.p["physics_rate"]
        cmd = self.cmd   # like the real driver, the last command is held
        nxt = step_car(self.state, self.car, cmd[0], cmd[1], dt)
        if collides(self.arena, self.car, nxt.pose):
            if not self.touching:
                self.bumps += 1
                self.bump_pub.publish(UInt32(data=self.bumps))
                self.get_logger().error(f"BUMP #{self.bumps} at ({nxt.x:.2f}, {nxt.y:.2f}) v={self.state.v:.2f}")
            self.touching = True
            self.state = CarState(self.state.x, self.state.y, self.state.yaw, 0.0)
        else:
            self.touching = False
            self.state = nxt
        self._referee()

        now = self._header(self.p["odom_frame"])
        m2o = TransformStamped(header=self._header(self.p["map_frame"]))
        m2o.child_frame_id = self.p["odom_frame"]
        m2o.transform.rotation.w = 1.0
        t = TransformStamped(header=now)
        t.child_frame_id = self.p["base_frame"]
        t.transform.translation.x, t.transform.translation.y = self.state.x, self.state.y
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = quat(self.state.yaw)
        self.tf.sendTransform([m2o, t])
        o = Odometry(header=now, child_frame_id=self.p["base_frame"])
        o.pose.pose = self._pose_msg(self.state.pose)
        o.twist.twist.linear.x = self.state.v
        self.odom_pub.publish(o)

    def _referee(self):
        """Zones are passable; note the first time the whole car is in another zone. Without
        Mission Control, a stop wholly inside the real exit ends the run."""
        if self.finished:
            return
        for colour, zone in self.arena.zones.items():
            if colour != self.arena.start_zone and colour not in self.zones_visited \
                    and whole_car_in(zone, self.car, self.state.pose):
                self.zones_visited.add(colour)
                if colour != self.arena.exit_colour:
                    self.get_logger().info(f"car wholly inside the {colour} zone (passing through: allowed)")
        if abs(self.state.v) <= 0.01 and not self.mission_seen \
                and whole_car_in(self.arena.zones[self.arena.exit_colour], self.car, self.state.pose):
            self.finished = self.arena.exit_colour
            self.get_logger().info(f"RUN ENDS: whole car inside {self.finished} (CORRECT exit), bumps={self.bumps}")

    def _on_status(self, msg):
        """Mission Control ends the run when it judges the whole car inside its exit."""
        self.mission_seen = True
        if self.finished or msg.state != MissionStatus.FINISHED:
            return
        chosen = next((c for c, v in CLUE.items() if v == msg.exit_color), None)
        inside = [c for c, z in self.arena.zones.items() if whole_car_in(z, self.car, self.state.pose)]
        self.finished = chosen or "none"
        if chosen and chosen in inside:
            verdict = "CORRECT exit" if chosen == self.arena.exit_colour else f"WRONG exit (the real exit is {self.arena.exit_colour})"
            self.get_logger().info(f"RUN ENDS: Mission Control finished ({msg.outcome}) with the whole car inside "
                                   f"{chosen} ({verdict}), bumps={self.bumps}")
        else:
            self.get_logger().info(f"RUN ENDS: Mission Control finished ({msg.outcome}) but the car is NOT wholly "
                                   f"inside {chosen or 'any exit'} (inside: {inside or 'no zone'}), bumps={self.bumps}")


def main(args=None):
    rclpy.init(args=args)
    node = SimWorld()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():  # Foxy has no rclpy.try_shutdown
            rclpy.shutdown()
