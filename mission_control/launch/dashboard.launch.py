from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "namespace", default_value="", description="Robot namespace of the mission controller"
        ),
        DeclareLaunchArgument(
            "host",
            default_value="127.0.0.1",
            description="Address to serve on. The default is reached through 'tailscale serve'. "
            "'tailscale' listens on this machine's Tailscale IPv4 instead.",
        ),
        DeclareLaunchArgument("port", default_value="8080"),
        DeclareLaunchArgument(
            "allow_commands",
            default_value="true",
            description="Show Start, Stop and Reset on the page",
        ),
        Node(
            package="mission_control",
            executable="mission_dashboard",
            namespace=LaunchConfiguration("namespace"),
            output="screen",
            parameters=[{
                "host": LaunchConfiguration("host"),
                "port": LaunchConfiguration("port"),
                "allow_commands": LaunchConfiguration("allow_commands"),
            }],
        ),
    ])
