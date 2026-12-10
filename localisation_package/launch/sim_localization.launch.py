from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package='car_localization', executable='localization_node',
             parameters=[{'landmark_topic': 'sim/landmarks'}],
             output='screen'),
        Node(package='car_localization', executable='sim_car',
             output='screen'),
    ])