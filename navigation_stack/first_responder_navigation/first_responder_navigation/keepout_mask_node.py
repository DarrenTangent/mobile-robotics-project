"""Publishes the keep-out mask for Nav2's KeepoutFilter (Humble), or for a second
costmap static layer (Foxy, which has no costmap filters).

Zones come from the shared zone file (<colour>_zone_bounds, as the Mission
Controller uses). The start zone is `start_zone`, or, if that is empty, the
first localisation pose inside exactly one zone: the same rule the Mission
Controller uses, so both agree. No mask is published until the start zone is
known, because the car must not start inside a keep-out zone.

Then every non-start zone is keep-out. When Perception publishes a valid exit
clue for this run, that zone alone is lifted. `exit_zone` lifts one by hand.

Foxy (`match_map_topic` set): a static layer resizes the whole costmap to the
grid it receives, so the mask is drawn on exactly the /map grid and redrawn when
that grid changes size. Other cells are `free_value` (-1 = unknown, so the
use_maximum combination never turns unknown map cells into free).
"""

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from first_responder_interfaces.msg import ExitClue

from .zones import (EXIT_CLUE_COLOURS, ZONE_COLOURS, bounds_from_params, keepout_colours, keepout_mask,
                    keepout_mask_on_grid, zone_containing)

NAN4 = [float("nan")] * 4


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
            ("match_map_topic", ""),   # Foxy: draw on this map's grid ("" = own grid, Humble)
            ("free_value", 0),         # Foxy: -1
            *((f"{c}_zone_bounds", NAN4) for c in ZONE_COLOURS),
        )}
        self.frame = p["global_frame"]
        self.resolution = p["resolution"]
        self.bounds = bounds_from_params(p)          # raises if the zone file is missing or invalid
        self.start_zone = p["start_zone"] or None
        if self.start_zone is not None and self.start_zone not in ZONE_COLOURS:
            raise ValueError(f"start_zone must be empty or one of {ZONE_COLOURS}, got {self.start_zone!r}")
        self.exit_zone = p["exit_zone"] or None
        self.started = self.get_clock().now()
        self.free_value = int(p["free_value"])
        self.map_geometry = None  # (width, height, resolution, origin_x, origin_y) when matching /map
        self.match_map = bool(p["match_map_topic"])

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        volatile = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        self.pub = self.create_publisher(OccupancyGrid, p["mask_topic"], latched)
        self.create_subscription(ExitClue, p["exit_clue_topic"], self._on_clue, volatile)
        self.pose_sub = self.create_subscription(PoseWithCovarianceStamped, p["pose_topic"], self._on_pose, volatile)
        if self.match_map:
            self.create_subscription(OccupancyGrid, p["match_map_topic"], self._on_map, latched)
        self.add_on_set_parameters_callback(self._on_params)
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

    def _publish(self):
        keep = keepout_colours(self.start_zone, self.exit_zone)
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
