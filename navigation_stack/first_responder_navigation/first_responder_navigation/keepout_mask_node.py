"""Publishes the keep-out mask for Nav2's KeepoutFilter.

Before the exit is known, every corner zone except the start zone is
keep-out, so the car never ends the run by accident. When Perception
publishes a valid exit clue for this run, that zone alone is lifted.
The `exit_zone` parameter lifts a zone by hand for testing.

Zone positions come only from launch parameters.
"""

import rclpy
from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from first_responder_interfaces.msg import ExitClue

from .zones import EXIT_CLUE_COLOURS, ZONE_COLOURS, keepout_colours, keepout_mask, zone_polygons

CORNERS = ("bottom_left", "bottom_right", "top_left", "top_right")


class KeepoutMask(Node):
    def __init__(self):
        super().__init__("keepout_mask")
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("global_frame", "map"),
            ("mask_topic", "keepout_filter_mask"),
            ("exit_clue_topic", "perception/exit_clue"),
            ("resolution", 0.05),
            ("start_zone", ""),
            ("exit_zone", ""),
            ("arena_width", 7.0),
            ("arena_length", 10.0),
            ("zone_size", 1.5),
            ("origin_in_map", [0.0, 0.0, 0.0]),
            *((f"corner_{c}", "") for c in CORNERS),
        )}
        self.frame = p["global_frame"]
        self.resolution = p["resolution"]
        self.start_zone = p["start_zone"]
        if self.start_zone not in ZONE_COLOURS:
            raise ValueError(f"start_zone must be one of {ZONE_COLOURS}, got {self.start_zone!r}")
        corners = {c: p[f"corner_{c}"] for c in CORNERS}
        self.polygons = zone_polygons(p["arena_width"], p["arena_length"], p["zone_size"], corners,
                                      tuple(p["origin_in_map"]))
        self.exit_zone = p["exit_zone"] or None
        self.started = self.get_clock().now()

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, p["mask_topic"], latched)
        clue_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(ExitClue, p["exit_clue_topic"], self._on_clue, clue_qos)
        self.add_on_set_parameters_callback(self._on_params)
        self._publish()

    def _set_exit(self, colour, why):
        if colour == self.start_zone:
            self.get_logger().warn(f"ignoring exit {colour!r}: it is the start zone")
            return
        if colour != self.exit_zone:
            self.exit_zone = colour
            self.get_logger().info(f"exit zone {colour!r} ({why}): lifting its keep-out")
            self._publish()

    def _on_clue(self, msg: ExitClue):
        if Time.from_msg(msg.stamp) < self.started:
            return  # a clue from an earlier run
        colour = EXIT_CLUE_COLOURS.get(msg.color)
        if colour is not None:  # UNKNOWN cannot select an exit
            self._set_exit(colour, "exit clue")

    def _on_params(self, params):
        for prm in params:
            if prm.name == "exit_zone":
                if prm.value and prm.value not in ZONE_COLOURS:
                    return SetParametersResult(successful=False, reason=f"exit_zone must be one of {ZONE_COLOURS}")
                if prm.value:
                    self._set_exit(prm.value, "parameter")
        return SetParametersResult(successful=True)

    def _publish(self):
        keep = keepout_colours(self.start_zone, self.exit_zone)
        grid, x0, y0 = keepout_mask(self.polygons, keep, self.resolution)
        msg = OccupancyGrid()
        msg.header.frame_id = self.frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.map_load_time = msg.header.stamp
        msg.info.resolution = float(self.resolution)
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.position.x, msg.info.origin.position.y = x0, y0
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
        rclpy.try_shutdown()
