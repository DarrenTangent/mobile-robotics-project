"""Publishes the keep-out mask for Nav2's KeepoutFilter (Humble), or for a second
costmap static layer (Foxy, which has no costmap filters).

Zones come from the shared zone file (<colour>_zone_bounds, as the Mission
Controller uses). The start zone is `start_zone`, or, if that is empty, the
first localisation pose inside exactly one zone: the same rule the Mission
Controller uses, so both agree. No mask is published until the start zone is
known, because the car must not start inside a keep-out zone.

Rules (2026-12-10): the car may drive through any zone; the run ends only when the
whole car is inside the zone it takes as the exit (Mission Control checks that). So
`zones_keepout` is false by default and the mask blocks nothing. Set it true for the
old rule: every non-start zone keep-out, the exit zone lifted once its clue is known
(`exit_zone` lifts one by hand).

Foxy (`match_map_topic` set): a static layer resizes the whole costmap to the
grid it receives, so the mask is drawn on exactly the /map grid and redrawn when
that grid changes size. Other cells are `free_value` (-1 = unknown, so the
use_maximum combination never turns unknown map cells into free).
"""

import math

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Path
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from visualization_msgs.msg import Marker, MarkerArray

from first_responder_interfaces.msg import ExitClue

from .zones import (EXIT_CLUE_COLOURS, ZONE_COLOURS, bounds_from_params, exit_poses_from_params,
                    keepout_colours, keepout_mask,
                    keepout_mask_on_grid, zone_containing)

NAN4 = [float("nan")] * 4
NAN3 = [float("nan")] * 3
RGB = {"red": (1.0, 0.1, 0.1), "blue": (0.1, 0.35, 1.0), "green": (0.1, 0.8, 0.2), "yellow": (1.0, 0.85, 0.0)}


class KeepoutMask(Node):
    def __init__(self):
        super().__init__("keepout_mask")
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("global_frame", "map"),
            ("mask_topic", "keepout_filter_mask"),
            ("exit_clue_topic", "perception/exit_clue"),
            ("pose_topic", "localization/pose"),
            ("resolution", 0.05),
            ("start_zone", ""),
            ("exit_zone", ""),
            ("zones_keepout", False),  # true: non-start zones are keep-out until the exit is known
            ("match_map_topic", ""),   # Foxy: draw on this map's grid ("" = own grid, Humble)
            ("free_value", 0),         # Foxy: -1
            *((f"{c}_zone_bounds", NAN4) for c in ZONE_COLOURS),
            *((f"{c}_exit_pose", NAN3) for c in ZONE_COLOURS),
            ("plan_topic", "plan"),
            ("markers_topic", "nav_markers"),
        )}
        self.frame = p["global_frame"]
        self.resolution = p["resolution"]
        self.bounds = bounds_from_params(p)          # raises if the zone file is missing or invalid
        self.exit_poses = exit_poses_from_params(p)
        self.goal = None  # end of the latest /plan, for the "current goal" marker
        self.start_zone = p["start_zone"] or None
        if self.start_zone is not None and self.start_zone not in ZONE_COLOURS:
            raise ValueError(f"start_zone must be empty or one of {ZONE_COLOURS}, got {self.start_zone!r}")
        self.exit_zone = p["exit_zone"] or None
        self.zones_keepout = bool(p["zones_keepout"])
        self.started = self.get_clock().now()
        self.free_value = int(p["free_value"])
        self.map_geometry = None  # (width, height, resolution, origin_x, origin_y) when matching /map
        self.match_map = bool(p["match_map_topic"])

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        volatile = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        self.pub = self.create_publisher(OccupancyGrid, p["mask_topic"], latched)
        # Visual aid (Foxglove / RViz): zones, keep-out state, exit poses, current goal.
        self.marker_pub = self.create_publisher(MarkerArray, p["markers_topic"], latched)
        self.create_subscription(Path, p["plan_topic"], self._on_plan, 1)
        # Resend every second: rosbridge (Foxglove) may subscribe without latching and would
        # otherwise only see the markers after the next change.
        self.create_timer(1.0, self._publish_markers)
        self.create_subscription(ExitClue, p["exit_clue_topic"], self._on_clue, volatile)
        self.pose_sub = self.create_subscription(PoseWithCovarianceStamped, p["pose_topic"], self._on_pose, volatile)
        if self.match_map:
            self.create_subscription(OccupancyGrid, p["match_map_topic"], self._on_map, latched)
        self.add_on_set_parameters_callback(self._on_params)
        self._publish_markers()
        if self.start_zone:
            self._publish()
        else:
            self.get_logger().info("waiting for a pose inside exactly one zone to infer the start zone")

    def _on_map(self, msg: OccupancyGrid):
        i = msg.info
        q = i.origin.orientation
        if abs(q.z) > 1e-6 or abs(q.x) > 1e-6 or abs(q.y) > 1e-6:
            self.get_logger().error("map origin is rotated: the keep-out mask cannot match it",
                                    throttle_duration_sec=10.0)
            return
        geometry = (i.width, i.height, round(i.resolution, 6), round(i.origin.position.x, 6),
                    round(i.origin.position.y, 6))
        if geometry != self.map_geometry:
            self.map_geometry = geometry
            if self.start_zone is not None:
                self._publish()

    def _on_pose(self, msg: PoseWithCovarianceStamped):
        if self.start_zone is not None or msg.header.frame_id.lstrip("/") != self.frame.lstrip("/"):
            return
        p = msg.pose.pose.position
        zone = zone_containing(self.bounds, p.x, p.y)
        if zone is not None:
            self.start_zone = zone
            self.get_logger().info(f"start zone inferred: {zone}")
            self._publish()

    def _set_exit(self, colour, why):
        if colour == self.start_zone:
            self.get_logger().warn(f"ignoring exit {colour!r}: it is the start zone")
            return
        if colour != self.exit_zone:
            self.exit_zone = colour
            self.get_logger().info(f"exit zone {colour!r} ({why}): lifting its keep-out")
            if self.start_zone is not None:
                self._publish()

    def _on_clue(self, msg: ExitClue):
        if Time.from_msg(msg.stamp) < self.started:
            return  # a clue from an earlier run
        colour = EXIT_CLUE_COLOURS.get(msg.color)
        if colour is not None:  # UNKNOWN cannot select an exit
            self._set_exit(colour, "exit clue")

    def _on_params(self, params):
        for prm in params:
            if prm.name == "exit_zone" and prm.value:
                if prm.value not in ZONE_COLOURS:
                    return SetParametersResult(successful=False, reason=f"exit_zone must be one of {ZONE_COLOURS}")
                self._set_exit(prm.value, "parameter")
        return SetParametersResult(successful=True)

    def _keepout(self) -> list:
        if not self.zones_keepout:
            return []      # zones are passable: nothing to block
        return keepout_colours(self.start_zone, self.exit_zone) if self.start_zone else list(ZONE_COLOURS)

    def _publish(self):
        keep = self._keepout()
        if self.match_map:
            if self.map_geometry is None:
                self.get_logger().info("keep-out mask waits for the first map")
                return
            width, height, resolution, x0, y0 = self.map_geometry
            grid = keepout_mask_on_grid(self.bounds, keep, width, height, resolution, x0, y0, self.free_value)
        else:
            resolution = self.resolution
            grid, x0, y0 = keepout_mask(self.bounds, keep, resolution)
        msg = OccupancyGrid()
        msg.header.frame_id = self.frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.map_load_time = msg.header.stamp
        msg.info.resolution = float(resolution)
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.position.x, msg.info.origin.position.y = float(x0), float(y0)
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.ravel().tolist()
        self.pub.publish(msg)
        self.get_logger().info(f"keep-out zones: {keep or 'none'}")
        self._publish_markers()

    # ------------------------------------------------------------------ markers (display only)
    def _on_plan(self, msg: Path):
        if msg.poses:
            p = msg.poses[-1].pose
            goal = (round(p.position.x, 2), round(p.position.y, 2), p.orientation)
            if self.goal is None or goal[:2] != self.goal[:2]:
                self.goal = goal
                self._publish_markers()

    def _marker(self, ns, mid, kind, rgba, x=0.0, y=0.0, z=0.0, scale=(0.1, 0.1, 0.1), text=""):
        m = Marker()
        m.header.frame_id = self.frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in scale)
        m.color.r, m.color.g, m.color.b, m.color.a = (float(v) for v in rgba)
        m.text = text
        return m

    def _publish_markers(self):
        keep = self._keepout()
        out = MarkerArray()
        for i, (colour, (x0, y0, x1, y1)) in enumerate(self.bounds.items()):
            r, g, b = RGB[colour]
            if colour == self.start_zone:
                state, alpha = "start", 0.35
            elif colour == self.exit_zone:
                state, alpha = "EXIT (open)", 0.7
            elif colour in keep:
                state, alpha = "keep-out", 0.12
            else:
                state, alpha = "", 0.3
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            out.markers.append(self._marker("zones", i, Marker.CUBE, (r, g, b, alpha), cx, cy, 0.01,
                                            (x1 - x0, y1 - y0, 0.02)))
            out.markers.append(self._marker("zone_labels", i, Marker.TEXT_VIEW_FACING, (1, 1, 1, 1), cx, cy, 0.4,
                                            (0.2, 0.2, 0.2), f"{colour} {state}".strip()))
        for i, (colour, (x, y, yaw)) in enumerate(self.exit_poses.items()):
            r, g, b = RGB[colour]
            m = self._marker("exit_poses", i, Marker.ARROW, (r, g, b, 1.0), x, y, 0.05, (0.45, 0.07, 0.07))
            m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            out.markers.append(m)
        if self.goal is not None:
            gx, gy, q = self.goal
            m = self._marker("goal", 0, Marker.ARROW, (1.0, 0.0, 1.0, 1.0), gx, gy, 0.1, (0.6, 0.12, 0.12))
            m.pose.orientation = q
            out.markers.append(m)
            out.markers.append(self._marker("goal", 1, Marker.TEXT_VIEW_FACING, (1.0, 0.0, 1.0, 1.0), gx, gy, 0.5,
                                            (0.2, 0.2, 0.2), f"goal ({gx:.1f}, {gy:.1f})"))
        self.marker_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = KeepoutMask()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():  # Foxy has no rclpy.try_shutdown
            rclpy.shutdown()
