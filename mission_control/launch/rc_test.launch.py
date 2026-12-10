"""Practice with a real gamepad and sensors, one mock viewpoint and operator-confirmed goals."""

from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    zones = PathJoinSubstitution([FindPackageShare("mission_control"), "config", "rc_test_zones.yaml"])
    return LaunchDescription([
        Node(package="mission_control", executable="mock_viewpoint", namespace="rc_test"),
        Node(package="mission_control", executable="rc_navigation", namespace="rc_test",
             remappings=[("mission/status", "/mission/status")], output="screen"),
        Node(package="mission_control", executable="mission_controller", parameters=[zones],
             remappings=[("navigate_to_pose", "/rc_test/navigate_to_pose"),
                         ("navigation/estimate_travel_time", "/rc_test/estimate_travel_time"),
                         ("exploration/viewpoints", "/rc_test/exploration/viewpoints")],
             output="screen"),
        Node(package="mission_control", executable="mission_dashboard",
             parameters=[{"host": "127.0.0.1", "port": 8084}], output="screen"),
    ])
