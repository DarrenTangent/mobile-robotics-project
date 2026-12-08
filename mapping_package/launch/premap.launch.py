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

Start the ZED wrapper first, then:
    ros2 launch mapping_package premap.launch.py [output_dir:=~/premap]
Save at any time (also saved on Ctrl+C):
    ros2 service call /mapping/save_premap std_srvs/srv/Trigger
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Return the launch description: the premap_builder node and its two arguments."""
    default_config = os.path.join(
        get_package_share_directory('mapping_package'), 'config', 'mapping.yaml')
    return LaunchDescription([
        DeclareLaunchArgument(
            'mapping_config', default_value=default_config,
            description='Path to mapping.yaml'),
        DeclareLaunchArgument(
            'output_dir', default_value='~/premap',
            description='Folder raw_grid.npz is written to'),
        Node(
            package='mapping_package',
            executable='premap_builder_node.py',
            name='premap_builder',
            output='screen',
            parameters=[{
                'mapping_config': LaunchConfiguration('mapping_config'),
                'output_dir': LaunchConfiguration('output_dir'),
            }],
        ),
    ])
