import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('car_localization')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(pkg, 'config', 'localization.yaml')),
        DeclareLaunchArgument('init_x', default_value='0.38'),
        DeclareLaunchArgument('init_y', default_value='1.5'),
        DeclareLaunchArgument('init_yaw', default_value='0.0'),
        Node(
            package='car_localization',
            executable='localization_node',
            name='localization_node',
            output='screen',
            parameters=[LaunchConfiguration('params_file'),
                        {'use_sim_time': LaunchConfiguration('use_sim_time')},
                        {'init_pose': [LaunchConfiguration('init_x'), LaunchConfiguration('init_y'),
               LaunchConfiguration('init_yaw')]}],
            # Remap here, never hard-code topic names in the node
            remappings=[('scan', '/scan'), ('odom', '/odom')]),
    ])