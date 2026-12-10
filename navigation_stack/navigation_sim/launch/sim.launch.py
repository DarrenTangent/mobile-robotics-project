"""Whole mission in simulation: stand-in world + navigation stack + Mission Controller.

    ros2 launch navigation_sim sim.launch.py                       # random arena
    ros2 launch navigation_sim sim.launch.py seed:=7               # reproducible arena
    ros2 launch navigation_sim sim.launch.py with_mission:=false   # navigation only; send goals from RViz
    ros2 launch navigation_sim sim.launch.py namespace:=robot
    ros2 launch navigation_sim sim.launch.py start_zone:=blue     # car starts in the blue zone

The same zone file configures the world, navigation and the Mission Controller,
exactly as on the day. The zone file is in Mapping's map frame (fixed to the
court), so it is the same for every start zone: `start_zone` puts the car at that
zone's centre (facing along the short wall, zones.start_pose). The Mission Controller (Ryan's mission_control package)
is started only if it is built in this workspace.
"""

from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from first_responder_navigation.params import load_yaml, zone_params
from first_responder_navigation.zones import ZONE_COLOURS, bounds_from_params, start_pose

NAV = "first_responder_navigation"


def _setup(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    nav_share = Path(get_package_share_directory(NAV))
    zones, robot_path, ns = arg("arena_zones"), arg("robot_config"), arg("namespace")
    robot = load_yaml(robot_path)
    start_zone = arg("start_zone")
    if start_zone not in ZONE_COLOURS:
        raise RuntimeError(f"start_zone must be one of {ZONE_COLOURS}, got {start_zone!r}")
    start = [float(v) for v in start_pose(bounds_from_params(zone_params(load_yaml(zones))), start_zone)]
    v, s, t = robot["vehicle"], robot["speeds"], robot["topics"]

    world = Node(
        package="navigation_sim", executable="sim_world", name="sim_world", namespace=ns, output="screen",
        parameters=[zones, {
            "seed": int(arg("seed")),
            "start_pose": start,
            "length": float(v["length"]), "width": float(v["width"]),
            "base_link_to_center": float(v["base_link_to_center"]),
            "minimum_turning_radius": float(v["minimum_turning_radius"]),
            "max_linear_vel": float(s["max_linear_vel"]), "max_accel": float(s["max_accel"]),
            "max_decel": float(s["max_decel"]), "backup_speed": float(s["backup_speed"]),
            "cmd_topic": t["cmd_vel_out"], "odom_topic": t["odom"], "pose_topic": t["pose"],
            "cloud_topic": t["pointcloud"], "map_topic": t["map"],
            "map_frame": robot["frames"]["map"], "odom_frame": robot["frames"]["odom"],
            "base_frame": robot["frames"]["base_link"],
        }])
    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(nav_share / "launch" / "navigation.launch.py")),
        launch_arguments={"arena_zones": zones, "robot_config": robot_path, "namespace": ns,
                          "start_zone": start_zone}.items())
    actions = [world, navigation]

    if arg("with_mission").lower() == "true":
        try:
            get_package_share_directory("mission_control")
        except PackageNotFoundError:
            actions.append(LogInfo(msg="[sim] mission_control is not built here: send goals yourself "
                                       "(RViz '2D Goal Pose' or ros2 action send_goal)"))
        else:
            actions.append(Node(package="mission_control", executable="mission_controller",
                                name="mission_controller", namespace=ns, output="screen",
                                parameters=[zones]))
    return actions


def generate_launch_description():
    nav_share = Path(get_package_share_directory(NAV))
    return LaunchDescription([
        DeclareLaunchArgument("seed", default_value="-1", description="arena seed (-1: random)"),
        DeclareLaunchArgument("with_mission", default_value="true",
                              description="also start the Mission Controller if it is built"),
        DeclareLaunchArgument("namespace", default_value=""),
        DeclareLaunchArgument("start_zone", default_value="red",
                              description="zone the simulated car starts in: red, yellow, green or blue"),
        DeclareLaunchArgument("arena_zones", default_value=str(nav_share / "config" / "arena_zones.yaml")),
        DeclareLaunchArgument("robot_config", default_value=str(nav_share / "config" / "robot.yaml")),
        OpaqueFunction(function=_setup),
    ])
