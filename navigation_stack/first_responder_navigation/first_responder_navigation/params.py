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

from .zones import ZONE_COLOURS, bounds_from_params, exit_heading_range, exit_poses_from_params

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
        "stop_bumper_x": round(front, 4),
        "planning_turning_radius": round(v["minimum_turning_radius"] * v.get("turning_radius_margin", 1.0), 4),
        "slowdown_polygon": _rect(front + cm["slowdown_front_extension"], rear, half_w + cm["side_margin"]),
        "max_velocity": [float(s["max_linear_vel"]), 0.0, round(w_max, 4)],
        "min_velocity": [-float(s["backup_speed"]), 0.0, -round(w_max, 4)],
        "max_accel": [float(s["max_accel"]), 0.0, round(s["max_accel"] / v["minimum_turning_radius"], 4)],
        "max_decel": [-float(s["max_decel"]), 0.0, -round(s["max_decel"] / v["minimum_turning_radius"], 4)],
        "filter_info_topic": ns_topic(namespace, "costmap_filter_info"),
        "mask_topic": ns_topic(namespace, "keepout_filter_mask"),
        # Backstop for blind reversing when the pose has no position: the longest BackUp at
        # backup_speed, plus half again.
        "max_reverse_distance": round(_max_reverse(robot) + 0.1, 4),
        "max_reverse_time": round(1.5 * (_max_reverse(robot) + 0.1) / s["backup_speed"], 2),
    }


def reversing_planned(robot: dict) -> bool:
    return bool(robot.get("reversing", {}).get("planned", False))


def _max_reverse(robot: dict) -> float:
    """Longest reverse in one go: the BackUp recovery, or a planned reverse section."""
    s = robot["speeds"]["max_backup_distance"]
    return max(s, robot["reversing"]["max_section"]) if reversing_planned(robot) else s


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
def zone_params(zones_file: dict) -> dict:
    """The ros__parameters of a wildcard ("/**") zone file such as config/arena_zones.yaml."""
    for key, section in (zones_file or {}).items():
        if isinstance(section, dict) and "ros__parameters" in section:
            return section["ros__parameters"]
    raise ParamError("zone file has no '/**: ros__parameters:' section")


def exit_fit_problems(vehicle: dict, bounds: dict, exits: dict, xy_tol: float, yaw_tol: float,
                      margin: float) -> list[str]:
    """Check the whole (unpadded) car ends inside the exit zone, with `margin` to spare, for
    every heading the Mission Controller may pick (the quadrant facing the corner) and any
    stop the goal checker accepts (within xy_tol and yaw_tol of the goal)."""
    problems = []
    pts = footprint_points(vehicle)
    for colour, pose in exits.items():
        x0, y0, x1, y1 = bounds[colour]
        lo, hi = exit_heading_range(bounds, pose)
        worst = math.inf
        n_yaw = 25
        for i in range(n_yaw):
            yaw = lo - yaw_tol + (hi - lo + 2 * yaw_tol) * i / (n_yaw - 1)
            c, s_ = math.cos(yaw), math.sin(yaw)
            for k in range(9):  # goal point, and 8 points on the xy tolerance circle
                ox = pose[0] + (xy_tol * math.cos(k * math.pi / 4) if k else 0.0)
                oy = pose[1] + (xy_tol * math.sin(k * math.pi / 4) if k else 0.0)
                for px, py in pts:
                    wx, wy = ox + c * px - s_ * py, oy + s_ * px + c * py
                    worst = min(worst, wx - x0, x1 - wx, wy - y0, y1 - wy)
        if worst < margin:
            problems.append(f"{colour} exit: the car can end {margin - worst:.3f} m short of fitting inside the zone "
                            f"(goal tolerance {xy_tol} m / {yaw_tol} rad, margin {margin} m); "
                            "move the exit pose towards the zone centre or tighten the goal tolerance")
    return problems


def validate(params: dict, robot: dict, start_zone: str, zones: dict) -> list[str]:
    """Raise ParamError for a broken rule; return warnings for doubtful values."""
    errors, warnings = [], []
    v, s, arena = robot["vehicle"], robot["speeds"], robot["arena"]
    rpp = _get(params, "controller_server.ros__parameters.FollowPath")
    smac = _get(params, "planner_server.ros__parameters.GridBased")
    gcm = _get(params, "global_costmap.global_costmap.ros__parameters")
    lcm = _get(params, "local_costmap.local_costmap.ros__parameters")
    goal = _get(params, "controller_server.ros__parameters.general_goal_checker")
    # Humble: behavior_server / behavior_plugins. Foxy: recoveries_server / recovery_plugins.
    behaviors = (params.get("behavior_server") or params["recoveries_server"])["ros__parameters"]
    behavior_plugins = behaviors.get("behavior_plugins", behaviors.get("recovery_plugins", []))

    half_w = v["width"] / 2 + v["footprint_padding"]
    if half_w >= MAX_PADDED_HALF_WIDTH:
        errors.append(f"padded half-width {half_w:.3f} m must be < {MAX_PADDED_HALF_WIDTH} m "
                      "or the 0.8 m gaps between obstacles are impassable")
    if v["minimum_turning_radius"] <= 0:
        errors.append("vehicle.minimum_turning_radius must be > 0")
    if v.get("turning_radius_margin", 1.0) < 1.0:
        errors.append("vehicle.turning_radius_margin must be >= 1: plans tighter than the car can turn")
    elif v.get("turning_radius_margin", 1.0) < 1.1:
        warnings.append("vehicle.turning_radius_margin < 1.1: the controller has little steering left "
                        "to correct errors on the tightest planned turns")
    follower = params.get("path_follower")
    if smac["motion_model_for_search"] == "REEDS_SHEPP":
        if not (reversing_planned(robot) and follower):
            errors.append("planner may plan reverse (REEDS_SHEPP) only with reversing.planned on Foxy, where "
                          "path_follower drives it: RPP would drive reverse sections forwards")
        if smac.get("smooth_path", False):
            errors.append("smooth_path must be off with REEDS_SHEPP: Foxy's smoother loses the headings "
                          "that mark reverse sections")
        if smac["reverse_penalty"] < 2.0:
            errors.append("reversing.penalty must be >= 2: reverse (blind) only when it clearly saves distance")
        if follower and follower["ros__parameters"]["max_reverse_section"] > 2 * robot["speeds"]["max_backup_distance"] + 1.0:
            warnings.append("reversing.max_section is long for a car with no rear camera")
    elif smac["motion_model_for_search"] != "DUBIN":
        errors.append("planner must use DUBIN (forward only) or REEDS_SHEPP with reversing.planned: "
                      "the car cannot turn on the spot")
    if smac["allow_unknown"] or not gcm["track_unknown_space"]:
        errors.append("unknown space must not be free: allow_unknown false, track_unknown_space true")
    if rpp.get("allow_reversing", False):  # Foxy's RPP has no such option and never reverses
        errors.append("RPP allow_reversing must be false")
    if rpp["use_rotate_to_heading"]:
        errors.append("RPP use_rotate_to_heading must be false: the car cannot turn on the spot")
    for name in behavior_plugins:
        if "spin" in name.lower() or "spin" in str(behaviors.get(name, {}).get("plugin", "")).lower():
            errors.append(f"behavior '{name}' is a spin: the car cannot turn on the spot")
    csf = {rpp["inflation_cost_scaling_factor"], gcm["inflation_layer"]["cost_scaling_factor"],
           lcm["inflation_layer"]["cost_scaling_factor"]}
    if len(csf) != 1:
        errors.append("RPP inflation_cost_scaling_factor must equal both inflation layers' cost_scaling_factor")
    steps = [b for b in s.get("throttle_steps", [0.0]) if b > 0]
    if steps and steps != sorted(set(steps)):
        errors.append("speeds.throttle_steps must be ascending (m/s); [0.0] for a driver with continuous speeds")
    elif steps and not steps[0] <= s["backup_speed"] < (steps[1] if len(steps) > 1 else float("inf")):
        warnings.append(f"speeds.backup_speed {s['backup_speed']} is outside the slowest throttle step "
                        f"({steps[0]}-{steps[1] if len(steps) > 1 else 'up'} m/s): the watchdog reverses "
                        "at the slowest step anyway")

    if start_zone and start_zone not in ZONE_COLOURS:
        errors.append(f"start_zone must be empty (infer from pose) or one of {ZONE_COLOURS}, got {start_zone!r}")
    try:
        bounds = bounds_from_params(zones)
    except ValueError as e:
        errors.append(f"zone file: {e}")
    else:
        exits = exit_poses_from_params(zones)
        errors += exit_fit_problems(v, bounds, exits, goal["xy_goal_tolerance"], goal["yaw_goal_tolerance"],
                                    arena["exit_margin"])
        if not exits:
            warnings.append("zone file has no <colour>_exit_pose: exit fit not checked")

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


def check_bt_xml(path, robot: dict, distro: str = "humble") -> None:
    """The behaviour tree must not spin, and may only back up slowly and backwards.

    BackUp's sign differs: Humble backs up for a positive backup_dist, Foxy for a
    negative one (a positive one drives forwards, blind into whatever is ahead).
    """
    root = ET.parse(path).getroot()
    if any(True for _ in root.iter("Spin")):
        raise ParamError(f"{Path(path).name} contains a Spin node: the car cannot turn on the spot")
    for node in root.iter("BackUp"):
        speed = float(node.get("backup_speed", "0.025"))
        if speed > robot["speeds"]["backup_speed"]:
            raise ParamError(f"BackUp speed {speed} in {Path(path).name} exceeds speeds.backup_speed")
        dist = float(node.get("backup_dist", "0.15" if distro == "humble" else "-0.15"))
        if abs(dist) > robot["speeds"]["max_backup_distance"]:
            raise ParamError(f"BackUp distance {abs(dist)} m in {Path(path).name} exceeds speeds.max_backup_distance")
        if (dist <= 0) if distro == "humble" else (dist >= 0):
            raise ParamError(f"BackUp backup_dist {dist} in {Path(path).name} would not reverse on {distro}: "
                             f"use a {'positive' if distro == 'humble' else 'negative'} distance")


# --------------------------------------------------------------------------- entry point
DISTROS = ("humble", "foxy")
OWN_FILTER_NODES = ("velocity_smoother", "collision_monitor")
HUMBLE_ONLY = ("behavior_server", "velocity_smoother", "collision_monitor", "costmap_filter_info_server")


def merge_foxy(nav2: dict, foxy: dict) -> dict:
    """The Foxy parameter set: nav2_params.yaml without its Humble-only sections, with
    every section of nav2_params_foxy.yaml replacing the one of the same name."""
    out = {k: copy.deepcopy(v) for k, v in nav2.items() if k not in HUMBLE_ONLY}
    out.update(copy.deepcopy(foxy))
    return out


def build_params(nav2: dict, robot: dict, zones_file: dict, *, start_zone: str = "", namespace: str = "",
                 bt_xml: str = "", own_filters: bool = False, distro: str = "humble",
                 nav2_foxy: dict = None) -> tuple[dict, list[str]]:
    """Return (final parameter dict, warnings). Raises ParamError on a broken rule.

    distro "foxy": nav2_foxy (config/nav2_params_foxy.yaml) replaces the Nav2 server
    sections, the watchdog stands in for the missing smoother and collision monitor
    (own_filters is forced on), and keepout_mask draws on the /map grid for the
    keep-out static layer.

    own_filters: the localisation watchdog smooths and runs the stop box instead of
    Nav2's velocity_smoother and collision_monitor (Foxy has neither). Those two are
    then dropped from the lifecycle manager, and the watchdog reads cmd_vel_nav.

    zones_file is the parsed shared zone file (config/arena_zones.yaml); the launch
    file also passes it to keepout_mask directly.
    """
    if distro not in DISTROS:
        raise ParamError(f"distro must be one of {DISTROS}, got {distro!r}")
    if distro == "foxy":
        if nav2_foxy is None:
            raise ParamError("distro foxy needs nav2_foxy (config/nav2_params_foxy.yaml)")
        nav2 = merge_foxy(nav2, nav2_foxy)
        own_filters = True
    robot = copy.deepcopy(robot)
    zones = zone_params(zones_file)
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
    if own_filters:
        watchdog = _get(params, "localisation_watchdog.ros__parameters")
        watchdog.update({"smooth": True, "stop_box_enabled": True, "cmd_in_topic": "cmd_vel_nav"})
        lifecycle = _get(params, "lifecycle_manager_navigation.ros__parameters")
        lifecycle["node_names"] = [n for n in lifecycle["node_names"] if n not in OWN_FILTER_NODES]
    follower = params.get("path_follower")
    if distro == "foxy" and reversing_planned(robot):
        smac = _get(params, "planner_server.ros__parameters.GridBased")
        smac.update({"motion_model_for_search": "REEDS_SHEPP", "smooth_path": False,
                     "reverse_penalty": float(robot["reversing"]["penalty"])})
        goal = _get(params, "controller_server.ros__parameters.general_goal_checker")
        progress = _get(params, "controller_server.ros__parameters.progress_checker")
        follower["ros__parameters"].update({   # one source of truth with the forward controller
            "lookahead": float(rpp["lookahead_dist"]),
            "slow_radius": float(rpp["regulated_linear_scaling_min_radius"]),
            "slow_speed": float(rpp["regulated_linear_scaling_min_speed"]),
            "min_approach_speed": float(rpp["min_approach_linear_velocity"]),
            "xy_goal_tolerance": float(goal["xy_goal_tolerance"]),
            "yaw_goal_tolerance": float(goal["yaw_goal_tolerance"]),
            "progress_radius": float(progress["required_movement_radius"]),
            "progress_time": float(progress["movement_time_allowance"]),
        })
    else:
        params.pop("path_follower", None)   # forward-only: controller_server's RPP drives
    if distro != "foxy" and reversing_planned(robot):
        extra_warnings = ["reversing.planned is Foxy-only (path_follower): Humble routes stay forward-only"]
    else:
        extra_warnings = []
    if distro == "foxy":
        _get(params, "keepout_mask.ros__parameters").update(
            {"match_map_topic": robot["topics"]["map"], "free_value": -1})
    warnings = validate(params, robot, start_zone, zones) + extra_warnings
    return params, warnings


FOLLOWER_ACTION = "follow_path_reversing"


def bt_with_follower(xml_text: str, server: str = FOLLOWER_ACTION) -> str:
    """The behaviour tree with every FollowPath sent to path_follower (server_name)."""
    import re
    if "<FollowPath" not in xml_text:
        raise ParamError("behaviour tree has no FollowPath to send to path_follower")
    return re.sub(r"<FollowPath(?![^>]*server_name)", f'<FollowPath server_name="{server}"', xml_text)


def wrap_namespace(params: dict, namespace: str) -> dict:
    """Nest node sections under the robot namespace, as nav2_bringup does."""
    ns = namespace.strip("/")
    return {ns: params} if ns else params
