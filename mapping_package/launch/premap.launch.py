# Copyright 2026 Kiran
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Phase 1: record the premap while the robot is driven by hand.

Starts the ZED wrapper (zed_camera.launch.py, camera_model from ``camera``)
and the builder:
    ros2 launch mapping_package premap.launch.py [camera:=zed2i] [output_dir:=~/premap]
Add ``zed:=false`` when the ZED wrapper is already running elsewhere.
``rviz:=true`` also opens RViz with ``config/premap.rviz`` (needs rviz2,
which is not a package dependency so the Jetson does not have to install it).
Recording starts on mapping/premap_start and is saved on mapping/premap_stop
(the Mission Controller calls both).  Without the Mission Controller, call
them by hand or pass ``autostart:=true`` to record from launch:
    ros2 service call /mapping/premap_start std_srvs/srv/Trigger
    ros2 service call /mapping/premap_stop std_srvs/srv/Trigger
Save without stopping (also saved on Ctrl+C while recording):
    ros2 service call /mapping/save_premap std_srvs/srv/Trigger
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Return the launch description: ZED wrapper, premap_builder, optional RViz."""
    share = get_package_share_directory('mapping_package')
    default_config = os.path.join(share, 'config', 'mapping.yaml')
    return LaunchDescription([
        DeclareLaunchArgument(
            'zed', default_value='true',
            description='Start the ZED wrapper; false if it already runs elsewhere'),
        DeclareLaunchArgument(
            'camera', default_value='zed2i',
            description='ZED camera_model passed to zed_camera.launch.py'),
        # FindPackageShare is only resolved when zed is true, so the file
        # still launches on a machine without zed_wrapper (with zed:=false).
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                [FindPackageShare('zed_wrapper'), '/launch/zed_camera.launch.py']),
            launch_arguments={'camera_model': LaunchConfiguration('camera')}.items(),
            condition=IfCondition(LaunchConfiguration('zed')),
        ),
        DeclareLaunchArgument(
            'mapping_config', default_value=default_config,
            description='Path to mapping.yaml'),
        DeclareLaunchArgument(
            'output_dir', default_value='~/premap',
            description='Folder raw_grid.npz is written to'),
        DeclareLaunchArgument(
            'preview_rate_hz', default_value='1.0',
            description='Rate of the mapping/premap_grid preview; 0 turns it off'),
        DeclareLaunchArgument(
            'autostart', default_value='false',
            description='Record from launch instead of waiting for mapping/premap_start'),
        DeclareLaunchArgument(
            'rviz', default_value='false',
            description='Also open RViz with config/premap.rviz'),
        Node(
            package='mapping_package',
            executable='premap_builder_node.py',
            name='premap_builder',
            output='screen',
            parameters=[{
                'mapping_config': LaunchConfiguration('mapping_config'),
                'output_dir': LaunchConfiguration('output_dir'),
                'preview_rate_hz': LaunchConfiguration('preview_rate_hz'),
                'autostart': LaunchConfiguration('autostart'),
            }],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='premap_rviz',
            arguments=['-d', os.path.join(share, 'config', 'premap.rviz')],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ])
