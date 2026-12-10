"""ros2 launch yolo_perception perception.launch.py weights:=/abs/path/v2_synth_best.pt [namespace:=...] [report:=false]"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('yolo_perception'), 'config', 'perception.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('weights', description='YOLO weights (.pt, .onnx or .engine), absolute path'),
        DeclareLaunchArgument('namespace', default_value='', description='robot namespace, same as the other packages'),
        DeclareLaunchArgument('debug_image', default_value='false', description='publish perception/debug_image'),
        DeclareLaunchArgument('report', default_value='true', description='also run report_node (writes the judges'' target file)'),
        Node(
            package='yolo_perception',
            executable='perception_node',
            name='yolo_perception',
            namespace=LaunchConfiguration('namespace'),
            parameters=[config, {'weights': LaunchConfiguration('weights'),
                                 'publish_debug_image': LaunchConfiguration('debug_image')}],
            output='screen',
        ),
        Node(
            package='yolo_perception',
            executable='report_node',
            name='target_report',
            namespace=LaunchConfiguration('namespace'),
            parameters=[config],
            condition=IfCondition(LaunchConfiguration('report')),
            output='screen',
        ),
    ])
