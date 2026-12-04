"""Build the final Nav2 parameter file and enforce the CLAUDE.md rules.

nav2_params.yaml holds tuning; robot.yaml holds car measurements, topics,
frames and arena geometry. A string "${a.b}" in nav2_params.yaml is replaced
by that value from robot.yaml, or from the computed "derived" / "launch"
sections. Launch refuses to start if a rule is broken.

Pure Python (numpy-free, ROS-free) so it is unit-tested without ROS.
"""

from __future__ import annotations

import copy
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ZONE_COLOURS = ("red", "blue", "green", "yellow")
CORNERS = ("bottom_left", "bottom_right", "top_left", "top_right")
MAX_PADDED_HALF_WIDTH = 0.4  # m: obstacles are only 0.8 m apart
_PLACEHOLDER = re.compile(r"^\$\{([A-Za-z0-9_.]+)\}$")


class ParamError(ValueError):
    """A parameter breaks a CLAUDE.md rule or cannot be resolved."""


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ns_topic(namespace: str, name: str) -> str:
    """Absolute topic name inside the robot namespace."""
    parts = [p for p in (namespace.strip("/"), name.strip("/")) if p]
    return "/" + "/".join(parts)


# --------------------------------------------------------------------------- geometry
def footprint_points(vehicle: dict) -> list[tuple[float, float]]:
    """Unpadded footprint rectangle in base_link (front-left, front-right, rear-right, rear-left)."""
    c, half_l, half_w = vehicle["base_link_to_center"], vehicle["length"] / 2, vehicle["width"] / 2
    front, rear = c + half_l, c - half_l
    return [(front, half_w), (front, -half_w), (rear, -half_w), (rear, half_w)]


def _point_segment_distance(p, a, b) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


def inscribed_radius(points, padding: float = 0.0) -> float:
    """Nav2's inscribed radius: closest footprint edge to base_link, after padding."""
    n = len(points)
    return min(_point_segment_distance((0.0, 0.0), points[i], points[(i + 1) % n]) for i in range(n)) + padding


def _rect(front: float, rear: float, half_w: float) -> list[float]:
    """Flat [x0, y0, x1, y1, ...] polygon, the format Humble's Collision Monitor wants."""
    return [round(v, 4) for v in (front, half_w, front, -half_w, rear, -half_w, rear, half_w)]


def derive(robot: dict, namespace: str = "") -> dict:
    v, s, cm = robot["vehicle"], robot["speeds"], robot["collision_monitor"]
    pts = footprint_points(v)
    pad = v["footprint_padding"]
    front, rear, half_w = pts[0][0] + pad, pts[2][0] - pad, pts[0][1] + pad
    w_max = s["max_linear_vel"] / v["minimum_turning_radius"]
    return {
        "footprint": "[" + ", ".join(f"[{x:.4f}, {y:.4f}]" for x, y in pts) + "]",
        "padded_half_width": round(half_w, 4),
        "inscribed_radius": round(inscribed_radius(pts, pad), 4),
        "stop_polygon": _rect(front + cm["stop_front_extension"], rear, half_w + cm["side_margin"]),
        "slowdown_polygon": _rect(front + cm["slowdown_front_extension"], rear, half_w + cm["side_margin"]),
        "max_velocity": [float(s["max_linear_vel"]), 0.0, round(w_max, 4)],
        "min_velocity": [-float(s["backup_speed"]), 0.0, -round(w_max, 4)],
        "max_accel": [float(s["max_accel"]), 0.0, round(s["max_accel"] / v["minimum_turning_radius"], 4)],
        "max_decel": [-float(s["max_decel"]), 0.0, -round(s["max_decel"] / v["minimum_turning_radius"], 4)],
        "filter_info_topic": ns_topic(namespace, "costmap_filter_info"),
        "mask_topic": ns_topic(namespace, "keepout_filter_mask"),
    }


# --------------------------------------------------------------------------- substitution
def _lookup(ctx: dict, path: str):
    node = ctx
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ParamError(f"nav2_params.yaml uses ${{{path}}}, which robot.yaml / params.py does not define")
        node = node[part]
    return node


def _as_param(value):
    """ROS parameters are strictly typed: numbers from robot.yaml become doubles."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return float(value)
    if isinstance(value, list):
        return [_as_param(v) for v in value]
    return value


def substitute(obj, ctx: dict):
    if isinstance(obj, dict):
        return {k: substitute(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute(v, ctx) for v in obj]
    if isinstance(obj, str):
        m = _PLACEHOLDER.match(obj.strip())
        if m:
            return _as_param(_lookup(ctx, m.group(1)))
        if "${" in obj:
            raise ParamError(f"placeholder must be the whole value: {obj!r}")
    return obj


def _get(params: dict, path: str):
    node = params
    for part in path.split("."):
        node = node[part]
    return node


# --------------------------------------------------------------------------- validation
def validate(params: dict, robot: dict, start_zone: str) -> list[str]:
    """Raise ParamError for a broken rule; return warnings for doubtful values."""
    errors, warnings = [], []
    v, s, arena = robot["vehicle"], robot["speeds"], robot["arena"]
    rpp = _get(params, "controller_server.ros__parameters.FollowPath")
    smac = _get(params, "planner_server.ros__parameters.GridBased")
    gcm = _get(params, "global_costmap.global_costmap.ros__parameters")
    lcm = _get(params, "local_costmap.local_costmap.ros__parameters")
    goal = _get(params, "controller_server.ros__parameters.general_goal_checker")
    behaviors = _get(params, "behavior_server.ros__parameters")

    half_w = v["width"] / 2 + v["footprint_padding"]
    if half_w >= MAX_PADDED_HALF_WIDTH:
        errors.append(f"padded half-width {half_w:.3f} m must be < {MAX_PADDED_HALF_WIDTH} m "
                      "or the 0.8 m gaps between obstacles are impassable")
    if v["minimum_turning_radius"] <= 0:
        errors.append("vehicle.minimum_turning_radius must be > 0")
    if smac["motion_model_for_search"] != "DUBIN":
        errors.append("planner must use DUBIN (forward only): the camera cannot see behind the car")
    if smac["allow_unknown"] or not gcm["track_unknown_space"]:
        errors.append("unknown space must not be free: allow_unknown false, track_unknown_space true")
    if rpp["allow_reversing"]:
        errors.append("RPP allow_reversing must be false")
    if rpp["use_rotate_to_heading"]:
        errors.append("RPP use_rotate_to_heading must be false: the car cannot turn on the spot")
    for name in behaviors["behavior_plugins"]:
        if "spin" in name.lower() or "spin" in str(behaviors.get(name, {}).get("plugin", "")).lower():
            errors.append(f"behavior '{name}' is a spin: the car cannot turn on the spot")
    csf = {rpp["inflation_cost_scaling_factor"], gcm["inflation_layer"]["cost_scaling_factor"],
           lcm["inflation_layer"]["cost_scaling_factor"]}
    if len(csf) != 1:
        errors.append("RPP inflation_cost_scaling_factor must equal both inflation layers' cost_scaling_factor")

    max_xy = (arena["zone_size"] - v["length"]) / 2 - arena["exit_margin"]
    if goal["xy_goal_tolerance"] > max_xy:
        errors.append(f"xy_goal_tolerance {goal['xy_goal_tolerance']} m > {max_xy:.3f} m: "
                      "the whole car might not end inside the exit zone")
    if start_zone not in ZONE_COLOURS:
        errors.append(f"start_zone must be one of {ZONE_COLOURS}, got {start_zone!r}")
    corners = arena["corners"]
    if set(corners) != set(CORNERS) or sorted(corners.values()) != sorted(ZONE_COLOURS):
        errors.append(f"arena.corners must map {CORNERS} to the four colours {ZONE_COLOURS} once each")

    if errors:
        raise ParamError("navigation parameters break CLAUDE.md rules:\n  - " + "\n  - ".join(errors))

    # Warnings: allowed, but probably wrong.
    for layer, cm in (("global", gcm), ("local", lcm)):
        if cm["inflation_layer"]["inflation_radius"] <= half_w:
            warnings.append(f"{layer} inflation_radius <= padded half-width: no cost gradient to keep the car off walls")
    brake = s["max_linear_vel"] * s["command_latency"] + s["max_linear_vel"] ** 2 / (2 * s["max_decel"])
    if robot["collision_monitor"]["stop_front_extension"] < brake:
        warnings.append(f"collision_monitor.stop_front_extension {robot['collision_monitor']['stop_front_extension']} m "
                        f"< braking distance {brake:.2f} m at max_linear_vel: the car may stop too late")
    if rpp["regulated_linear_scaling_min_radius"] < v["minimum_turning_radius"]:
        warnings.append("regulated_linear_scaling_min_radius < minimum_turning_radius: tight curves are not slowed")
    return warnings


def check_bt_xml(path, robot: dict) -> None:
    """The behaviour tree must not spin, and may only back up slowly."""
    root = ET.parse(path).getroot()
    if any(True for _ in root.iter("Spin")):
        raise ParamError(f"{Path(path).name} contains a Spin node: the car cannot turn on the spot")
    for node in root.iter("BackUp"):
        speed = float(node.get("backup_speed", "0.025"))
        if speed > robot["speeds"]["backup_speed"]:
            raise ParamError(f"BackUp speed {speed} in {Path(path).name} exceeds speeds.backup_speed")


# --------------------------------------------------------------------------- entry point
def build_params(nav2: dict, robot: dict, *, start_zone: str, namespace: str = "",
                 arena_origin=None, bt_xml: str = "") -> tuple[dict, list[str]]:
    """Return (final parameter dict, warnings). Raises ParamError on a broken rule."""
    robot = copy.deepcopy(robot)
    if arena_origin is not None:
        robot["arena"]["origin_in_map"] = [float(x) for x in arena_origin]
    ctx = {**robot, "derived": derive(robot, namespace),
           "launch": {"start_zone": start_zone, "bt_xml": bt_xml}}
    params = substitute(copy.deepcopy(nav2), ctx)

    # Keep our nodes consistent with the controller instead of duplicating values.
    rpp = _get(params, "controller_server.ros__parameters.FollowPath")
    cost = _get(params, "cost_service.ros__parameters")
    cost.update({
        "max_linear_vel": float(rpp["desired_linear_vel"]),
        "min_regulated_vel": float(rpp["regulated_linear_scaling_min_speed"]),
        "cost_scaling_dist": float(rpp["cost_scaling_dist"]),
        "cost_scaling_gain": float(rpp["cost_scaling_gain"]),
        "inflation_cost_scaling_factor": float(rpp["inflation_cost_scaling_factor"]),
    })
    a = robot["arena"]
    keepout = _get(params, "keepout_mask.ros__parameters")
    keepout.update({
        "arena_width": float(a["width"]),
        "arena_length": float(a["length"]),
        "zone_size": float(a["zone_size"]),
        "origin_in_map": [float(x) for x in a["origin_in_map"]],
        **{f"corner_{c}": a["corners"][c] for c in CORNERS},
    })

    warnings = validate(params, robot, start_zone)
    return params, warnings


def wrap_namespace(params: dict, namespace: str) -> dict:
    """Nest node sections under the robot namespace, as nav2_bringup does."""
    ns = namespace.strip("/")
    return {ns: params} if ns else params
