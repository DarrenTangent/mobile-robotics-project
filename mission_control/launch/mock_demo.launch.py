from launch import LaunchDescription
from launch_ros.actions import Node

from mission_control.mock_world import MOCK_EXIT, MOCK_ZONE_BOUNDS


def generate_launch_description():
    return LaunchDescription([
        Node(package="mission_control", executable="mock_world", namespace="mock_mission"),
        Node(
            package="mission_control",
            executable="mission_controller",
            namespace="mock_mission",
            output="screen",
            parameters=[{**MOCK_ZONE_BOUNDS, "blue_exit_pose": MOCK_EXIT}],
        ),
    ])
