import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch(context):
    lc = lambda name: LaunchConfiguration(name).perform(context)
    init_pose = [float(lc('init_x')), float(lc('init_y')), float(lc('init_yaw'))]
    return [Node(
        package='car_localization',
        executable='localization_node',
        name='localization_node',
        output='screen',
        parameters=[lc('params_file'),
                    {'use_sim_time': lc('use_sim_time') == 'true',
                     'use_walls': lc('use_walls') == 'true',
                     'init_pose': init_pose}],
    )]


def generate_launch_description():
    pkg = get_package_share_directory('car_localization')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('use_walls', default_value='true'),
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(pkg, 'config', 'localization.yaml')),
        DeclareLaunchArgument('init_x', default_value='0.38'),
        DeclareLaunchArgument('init_y', default_value='1.5'),
        DeclareLaunchArgument('init_yaw', default_value='0.0'),
        OpaqueFunction(function=_launch),
    ])