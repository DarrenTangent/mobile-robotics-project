from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mission_control.mock_world import MOCK_EXIT, MOCK_ZONE_BOUNDS


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "dashboard_host",
            default_value="127.0.0.1",
            description="Dashboard address. The default is reached through 'tailscale serve'. "
            "'tailscale' listens on this machine's Tailscale IPv4 instead.",
        ),
        DeclareLaunchArgument(
            "drive_speed",
            default_value="0.5",
            description="Mock car speed in m/s. 0 teleports to each goal.",
        ),
        Node(
            package="mission_control",
            executable="mock_world",
            namespace="mock_mission",
            output="screen",
            parameters=[{"drive_speed": LaunchConfiguration("drive_speed")}],
        ),
        Node(
            package="mission_control",
            executable="mission_controller",
            namespace="mock_mission",
            output="screen",
            parameters=[{**MOCK_ZONE_BOUNDS, "blue_exit_pose": MOCK_EXIT, "require_declared_start": False}],
        ),
        Node(
            package="mission_control",
            executable="mission_dashboard",
            namespace="mock_mission",
            output="screen",
            parameters=[{"host": LaunchConfiguration("dashboard_host")}],
        ),
    ])
