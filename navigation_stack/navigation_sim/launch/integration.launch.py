"""Integration test: Mapping -> Mission Control -> Navigation, the car simulated.

    ros2 launch navigation_sim integration.launch.py map:=~/premap/arena1/prior_map.yaml start_zone:=red
    ros2 launch navigation_sim integration.launch.py map:=~/itest_map/prior_map.yaml seed:=2 with_mission:=false

Real nodes from each team:
  Mapping          map_server on the prior map (/prior_map), live_map relaying it to /map
                   (update:=false: no camera correction), viewpoint_node -> exploration/viewpoints
  Mission Control  mission_controller, with the same zone file
  Navigation       the whole stack (navigation.launch.py)
Simulated (navigation_sim in integration mode): the car, localisation (TF, pose),
the ZED point cloud and Perception (standees, exit clue), in the world the map
describes. It publishes neither /map nor viewpoints: those come from Mapping.

The zone file must be in Mapping's court frame (make_arena_zones --mapping-arena).
"""

from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from first_responder_navigation.params import load_yaml

NAV = "first_responder_navigation"


def _setup(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    nav_share = Path(get_package_share_directory(NAV))
    map_yaml = str(Path(arg("map")).expanduser())
    zones, robot_path = arg("arena_zones"), arg("robot_config")
    robot = load_yaml(robot_path)
    v, s, t = robot["vehicle"], robot["speeds"], robot["topics"]
    actions = []

    try:
        mapping_share = Path(get_package_share_directory("mapping_package"))
    except PackageNotFoundError:
        return [LogInfo(msg="[integration] mapping_package is not built here: "
                            "bash integration_test.sh build")]
    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(mapping_share / "launch" / "live_map.launch.py")),
        launch_arguments={"map": map_yaml, "update": arg("mapping_update"), "viewpoints": "true",
                          "output_dir": "/tmp/itest_live_map"}.items()))

    actions.append(Node(
        package="navigation_sim", executable="sim_world", name="sim_world", output="screen",
        parameters=[zones, {
            "seed": int(arg("seed")), "start_zone": arg("start_zone"), "world_map": map_yaml,
            "length": float(v["length"]), "width": float(v["width"]),
            "base_link_to_center": float(v["base_link_to_center"]),
            "minimum_turning_radius": float(v["minimum_turning_radius"]),
            "max_linear_vel": float(s["max_linear_vel"]), "max_accel": float(s["max_accel"]),
            "max_decel": float(s["max_decel"]), "backup_speed": float(s["backup_speed"]),
            "cmd_topic": t["cmd_vel_out"], "odom_topic": t["odom"], "pose_topic": t["pose"],
            "cloud_topic": t["pointcloud"],
            "map_frame": robot["frames"]["map"], "odom_frame": robot["frames"]["odom"],
            "base_frame": robot["frames"]["base_link"],
        }]))

    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(nav_share / "launch" / "navigation.launch.py")),
        launch_arguments={"arena_zones": zones, "robot_config": robot_path,
                          "start_zone": arg("start_zone")}.items()))

    if arg("with_mission").lower() == "true":
        try:
            get_package_share_directory("mission_control")
        except PackageNotFoundError:
            actions.append(LogInfo(msg="[integration] mission_control is not built here"))
        else:
            actions.append(Node(package="mission_control", executable="mission_controller",
                                name="mission_controller", output="screen",
                                # The simulated pose is true, so the start zone is inferred from it.
                                parameters=[zones, {"require_declared_start": False}]))
    return actions


def generate_launch_description():
    nav_share = Path(get_package_share_directory(NAV))
    return LaunchDescription([
        DeclareLaunchArgument("map", description="Mapping prior map YAML (premap_process.py or make_test_map)"),
        DeclareLaunchArgument("arena_zones", default_value=str(nav_share / "config" / "arena_zones_court.yaml"),
                              description="zone file in Mapping's court frame"),
        DeclareLaunchArgument("start_zone", default_value="red"),
        DeclareLaunchArgument("seed", default_value="1", description="standee placement and exit"),
        DeclareLaunchArgument("with_mission", default_value="true"),
        DeclareLaunchArgument("mapping_update", default_value="false",
                              description="live_map camera correction (true needs the cloud in the map frame)"),
        DeclareLaunchArgument("robot_config", default_value=str(nav_share / "config" / "robot.yaml")),
        OpaqueFunction(function=_setup),
    ])
