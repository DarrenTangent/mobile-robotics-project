from __future__ import annotations

from collections.abc import Sequence
from math import atan2, copysign, cos, isfinite, pi, radians, remainder, sin, tau
from typing import Any, NamedTuple

from first_responder_interfaces.msg import ExitClue
from geometry_msgs.msg import Point, PoseStamped
from rclpy.node import Node

ZONE_NAMES: dict[int, str] = {
    ExitClue.RED: "red",
    ExitClue.BLUE: "blue",
    ExitClue.GREEN: "green",
    ExitClue.YELLOW: "yellow",
}


class ZoneBounds(NamedTuple):
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def contains(self, point: Point) -> bool:
        return self.min_x <= point.x <= self.max_x and self.min_y <= point.y <= self.max_y

    def center(self) -> tuple[float, float]:
        return (self.min_x + self.max_x) / 2, (self.min_y + self.max_y) / 2


ZONE_COLORS: dict[str, int] = {name: color for color, name in ZONE_NAMES.items()}


def parse_start(zone_name: Any, heading_deg: Any) -> tuple[int | None, float]:
    """The zone colour and the heading in radians, in (-pi, pi], of an operator's start
    declaration. An empty zone name means none (the start zone follows the pose again).
    Raises ValueError with a message for the operator."""
    name = str(zone_name).strip().lower()
    try:
        degrees = float(heading_deg)
    except (TypeError, ValueError):
        raise ValueError(f"The heading must be a number of degrees, not {heading_deg!r}") from None
    if not isfinite(degrees):
        raise ValueError("The heading must be a finite number of degrees")
    if not name:
        return None, 0.0
    if name not in ZONE_COLORS:
        raise ValueError(f"Unknown start zone {zone_name!r}; use red, blue, green or yellow")
    yaw = remainder(radians(degrees), tau)
    return ZONE_COLORS[name], yaw + tau if yaw <= -pi else yaw


def map_pose(x: float, y: float, yaw: float) -> PoseStamped:
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.pose.position.x = x
    pose.pose.position.y = y
    pose.pose.orientation.z = sin(yaw / 2)
    pose.pose.orientation.w = cos(yaw / 2)
    return pose


def exit_approach_headings(
    offset_x: float, offset_y: float, reference_heading: float
) -> tuple[float, float, float]:
    """Both edges of the quadrant facing the exit corner, and the reference heading
    between them if strictly inside the quadrant, else the diagonal."""
    diagonal = atan2(copysign(1.0, offset_y), copysign(1.0, offset_x))
    half_quadrant = tau / 8
    offset = remainder(reference_heading - diagonal, tau)
    interior = diagonal + offset if abs(offset) < half_quadrant else diagonal
    return diagonal - half_quadrant, interior, diagonal + half_quadrant


def footprint_inside(zone: ZoneBounds, x: float, y: float, yaw: float, length: float, width: float,
                     base_to_center: float, margin: float = 0.0) -> bool:
    """Whether the whole car rectangle (base_link at x, y; centre base_to_center ahead of it)
    lies inside zone, at least margin from every edge."""
    c, s = cos(yaw), sin(yaw)
    front, rear, half = base_to_center + length / 2, base_to_center - length / 2, width / 2
    for u, v in ((front, half), (front, -half), (rear, -half), (rear, half)):
        px, py = x + c * u - s * v, y + s * u + c * v
        if not (zone.min_x + margin <= px <= zone.max_x - margin and zone.min_y + margin <= py <= zone.max_y - margin):
            return False
    return True


def load_zones(node: Node) -> tuple[dict[int, ZoneBounds], dict[int, list[PoseStamped]]]:
    """Declare the zone parameters on node and return all four zone bounds and the
    exit goals, or two empty dicts if any zone is invalid.

    exit_headings: "quadrant" (default) offers the quadrant edges and an interior heading;
    "reference" offers only the zone file's exit heading (the real sheets, where the car
    fits best lying along the sheet)."""
    headings_mode = node.declare_parameter("exit_headings", "quadrant").value
    zone_bounds: dict[int, ZoneBounds] = {}
    exit_poses: dict[int, Sequence[float]] = {}
    for color, name in ZONE_NAMES.items():
        exit_pose = read_finite_array(node, f"{name}_exit_pose", 3)
        if exit_pose is not None:
            exit_poses[color] = exit_pose
        bounds = read_finite_array(node, f"{name}_zone_bounds", 4)
        if bounds is not None:
            zone = ZoneBounds(*bounds)
            if zone.min_x < zone.max_x and zone.min_y < zone.max_y:
                zone_bounds[color] = zone

    if zone_bounds.keys() != ZONE_NAMES.keys():
        node.get_logger().warning("Waiting for valid bounds for all four map zones.")
        return {}, {}

    zones = zone_bounds.values()
    center_x = (min(zone.min_x for zone in zones) + max(zone.max_x for zone in zones)) / 2
    center_y = (min(zone.min_y for zone in zones) + max(zone.max_y for zone in zones)) / 2
    exit_goals: dict[int, list[PoseStamped]] = {}
    for color, (x, y, reference_heading) in exit_poses.items():
        if headings_mode == "reference":
            headings = (reference_heading,)
        else:
            headings = exit_approach_headings(x - center_x, y - center_y, reference_heading)
        exit_goals[color] = [map_pose(x, y, heading) for heading in headings]
    return zone_bounds, exit_goals


def read_finite_array(node: Node, name: str, size: int) -> Sequence[float] | None:
    # NaN default: ROS can't infer a parameter type from an empty list.
    values = node.declare_parameter(name, [float("nan")] * size).value
    if len(values) == size and all(isfinite(value) for value in values):
        return values
    return None


def zone_containing(zone_bounds: dict[int, ZoneBounds], point: Point) -> int | None:
    """The one zone containing point, or None if it is in none or several."""
    matches = [color for color, bounds in zone_bounds.items() if bounds.contains(point)]
    return matches[0] if len(matches) == 1 else None
