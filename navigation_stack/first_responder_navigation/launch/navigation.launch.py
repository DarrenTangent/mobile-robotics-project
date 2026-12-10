"""Launch the navigation stack (ROS 2 Humble).

    ros2 launch first_responder_navigation navigation.launch.py arena_zones:=/path/arena_zones.yaml
    ros2 launch first_responder_navigation navigation.launch.py namespace:=robot start_zone:=red
    ros2 launch first_responder_navigation navigation.launch.py distro:=foxy   (default: $ROS_DISTRO)

The zone file is the one the Mission Controller loads (make_arena_zones writes it).
The start zone is inferred from the first pose inside exactly one zone unless given.

Velocity chain:
    controller_server / behavior_server -> cmd_vel_nav -> velocity_smoother
    -> cmd_vel_smoothed -> collision_monitor -> cmd_vel_safe
    -> localisation_watchdog -> topics.cmd_vel_out (car driver, TBD)
On Foxy (no velocity_smoother or collision_monitor) the watchdog reads
cmd_vel_nav and does the smoothing and stop box itself. With robot.yaml
reversing.planned, routes may reverse and path_follower (not controller_server's
RPP, which cannot reverse) drives them: the behaviour tree's FollowPath goes to
it by server_name, and controller_server stays for the local costmap. recoveries_server
replaces behavior_server, and keep-out is a costmap static layer instead of a
costmap filter (config/nav2_params_foxy.yaml).

Not launched here (other packages): /map (Mapping), map -> odom -> base_link
TF (Localisation), the ZED camera, and the car driver.
"""

import os
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from first_responder_navigation.params import (bt_with_follower, build_params, check_bt_xml, load_yaml,
                                                reversing_planned, wrap_namespace)

PKG = "first_responder_navigation"


def _setup(context):
    share = Path(get_package_share_directory(PKG))
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    namespace = arg("namespace")
    robot_path, nav2_path = arg("robot_config"), arg("nav2_params")
    distro = arg("distro")
    foxy = distro == "foxy"
    bt_xml = str(share / "behavior_trees" / ("navigate_no_spin_foxy.xml" if foxy else "navigate_no_spin.xml"))
    zones_path = arg("arena_zones")

    robot = load_yaml(robot_path)
    check_bt_xml(bt_xml, robot, distro)
    reversing = foxy and reversing_planned(robot)
    if reversing:  # FollowPath goes to path_follower, which can drive reverse sections
        tree = tempfile.NamedTemporaryFile("w", prefix="nav_bt_", suffix=".xml", delete=False)
        with tree:
            tree.write(bt_with_follower(Path(bt_xml).read_text()))
        bt_xml = tree.name
        check_bt_xml(bt_xml, robot, distro)
    params, warnings = build_params(load_yaml(nav2_path), robot, load_yaml(zones_path),
                                    start_zone=arg("start_zone"), namespace=namespace, bt_xml=bt_xml,
                                    distro=distro,
                                    nav2_foxy=load_yaml(arg("nav2_params_foxy")) if foxy else None)
    out = tempfile.NamedTemporaryFile("w", prefix="nav_params_", suffix=".yaml", delete=False)
    with out:
        yaml.safe_dump(wrap_namespace(params, namespace), out, sort_keys=False)

    actions = [LogInfo(msg=f"[navigation] WARNING: {w}") for w in warnings]
    actions.append(LogInfo(msg=f"[navigation] parameters written to {out.name}"))
    actions.append(LogInfo(msg=f"[navigation] {distro}: smoothing and stop box by "
                           + ("localisation_watchdog" if foxy else "Nav2 velocity_smoother + collision_monitor")))
    actions.append(LogInfo(msg="[navigation] routes: " + (
        f"may reverse up to {robot['reversing']['max_section']} m (no rear camera), driven by path_follower"
        if reversing else "forward-only, driven by controller_server (reversing only in BackUp)")))

    common = dict(namespace=namespace, output="screen", parameters=[out.name])
    nav_cmd = [("cmd_vel", "cmd_vel_nav")]
    actions += [
        Node(package="nav2_controller", executable="controller_server", name="controller_server",
             remappings=nav_cmd, **common),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", **common),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", **common),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_navigation", **common),
        Node(package=PKG, executable="keepout_mask", name="keepout_mask", namespace=namespace,
             output="screen", parameters=[out.name, zones_path]),
        Node(package=PKG, executable="cost_service", name="cost_service", **common),
        Node(package=PKG, executable="localisation_watchdog", name="localisation_watchdog", **common),
    ]
    if reversing:
        actions.append(Node(package=PKG, executable="path_follower", name="path_follower", **common))
    if foxy:
        actions.append(Node(package="nav2_recoveries", executable="recoveries_server", name="recoveries_server",
                            remappings=nav_cmd, **common))
    else:
        actions += [
            Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server",
                 remappings=nav_cmd, **common),
            Node(package="nav2_map_server", executable="costmap_filter_info_server",
                 name="costmap_filter_info_server", **common),
            Node(package="nav2_velocity_smoother", executable="velocity_smoother", name="velocity_smoother",
                 remappings=nav_cmd, **common),
            Node(package="nav2_collision_monitor", executable="collision_monitor", name="collision_monitor",
                 **common),
        ]
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory(PKG))
    return LaunchDescription([
        DeclareLaunchArgument("arena_zones", default_value=str(share / "config" / "arena_zones.yaml"),
                              description="Shared zone file (the same one the Mission Controller loads)"),
        DeclareLaunchArgument("start_zone", default_value="",
                              description="red|blue|green|yellow, or empty to infer it from the pose"),
        DeclareLaunchArgument("distro", default_value=os.environ.get("ROS_DISTRO", "humble"),
                              description="humble or foxy: picks the Nav2 servers, parameters and behaviour tree"),
        DeclareLaunchArgument("namespace", default_value="", description="Robot namespace (same for every package)"),
        DeclareLaunchArgument("robot_config", default_value=str(share / "config" / "robot.yaml")),
        DeclareLaunchArgument("nav2_params", default_value=str(share / "config" / "nav2_params.yaml")),
        DeclareLaunchArgument("nav2_params_foxy", default_value=str(share / "config" / "nav2_params_foxy.yaml"),
                              description="Foxy replacements for the Nav2 server sections (distro:=foxy)"),
        OpaqueFunction(function=_setup),
    ])
