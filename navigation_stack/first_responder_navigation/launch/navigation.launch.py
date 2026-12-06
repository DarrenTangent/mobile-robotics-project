"""Launch the navigation stack (ROS 2 Humble).

    ros2 launch first_responder_navigation navigation.launch.py arena_zones:=/path/arena_zones.yaml
    ros2 launch first_responder_navigation navigation.launch.py namespace:=robot start_zone:=red

The zone file is the one the Mission Controller loads (make_arena_zones writes it).
The start zone is inferred from the first pose inside exactly one zone unless given.

Velocity chain:
    controller_server / behavior_server -> cmd_vel_nav -> velocity_smoother
    -> cmd_vel_smoothed -> collision_monitor -> cmd_vel_safe
    -> localisation_watchdog -> topics.cmd_vel_out (car driver, TBD)

Not launched here (other packages): /map (Mapping), map -> odom -> base_link
TF (Localisation), the ZED camera, and the car driver.
"""

import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from first_responder_navigation.params import build_params, check_bt_xml, load_yaml, wrap_namespace

PKG = "first_responder_navigation"


def _setup(context):
    share = Path(get_package_share_directory(PKG))
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    namespace = arg("namespace")
    robot_path, nav2_path = arg("robot_config"), arg("nav2_params")
    bt_xml = str(share / "behavior_trees" / "navigate_no_spin.xml")
    zones_path = arg("arena_zones")

    robot = load_yaml(robot_path)
    check_bt_xml(bt_xml, robot)
    params, warnings = build_params(load_yaml(nav2_path), robot, load_yaml(zones_path),
                                    start_zone=arg("start_zone"), namespace=namespace, bt_xml=bt_xml)
    out = tempfile.NamedTemporaryFile("w", prefix="nav_params_", suffix=".yaml", delete=False)
    with out:
        yaml.safe_dump(wrap_namespace(params, namespace), out, sort_keys=False)

    actions = [LogInfo(msg=f"[navigation] WARNING: {w}") for w in warnings]
    actions.append(LogInfo(msg=f"[navigation] parameters written to {out.name}"))

    common = dict(namespace=namespace, output="screen", parameters=[out.name])
    nav_cmd = [("cmd_vel", "cmd_vel_nav")]
    actions += [
        Node(package="nav2_controller", executable="controller_server", name="controller_server",
             remappings=nav_cmd, **common),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", **common),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server",
             remappings=nav_cmd, **common),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", **common),
        Node(package="nav2_velocity_smoother", executable="velocity_smoother", name="velocity_smoother",
             remappings=nav_cmd, **common),
        Node(package="nav2_collision_monitor", executable="collision_monitor", name="collision_monitor",
             **common),
        Node(package="nav2_map_server", executable="costmap_filter_info_server",
             name="costmap_filter_info_server", **common),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_navigation", **common),
        Node(package=PKG, executable="keepout_mask", name="keepout_mask", namespace=namespace,
             output="screen", parameters=[out.name, zones_path]),
        Node(package=PKG, executable="cost_service", name="cost_service", **common),
        Node(package=PKG, executable="localisation_watchdog", name="localisation_watchdog", **common),
    ]
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory(PKG))
    return LaunchDescription([
        DeclareLaunchArgument("arena_zones", default_value=str(share / "config" / "arena_zones.yaml"),
                              description="Shared zone file (the same one the Mission Controller loads)"),
        DeclareLaunchArgument("start_zone", default_value="",
                              description="red|blue|green|yellow, or empty to infer it from the pose"),
        DeclareLaunchArgument("namespace", default_value="", description="Robot namespace (same for every package)"),
        DeclareLaunchArgument("robot_config", default_value=str(share / "config" / "robot.yaml")),
        DeclareLaunchArgument("nav2_params", default_value=str(share / "config" / "nav2_params.yaml")),
        OpaqueFunction(function=_setup),
    ])
