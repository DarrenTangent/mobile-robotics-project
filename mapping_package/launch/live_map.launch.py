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
Run: the prior map on ``/prior_map`` and ``live_map`` republishing it as ``/map``.

    ros2 launch mapping_package live_map.launch.py map:=~/premap/run2/prior_map.yaml

Starts ``prior_map.launch.py`` (nav2_map_server on ``/prior_map``) and the
``live_map`` node, which corrects the map from the camera during the run.
Needs the ZED cloud and TF ``map`` -> camera (Localisation).
``update:=false`` relays the prior map to ``/map`` unchanged.
``viewpoints:=true`` (default) also starts ``viewpoint_node.py``, which publishes
the fixed list in ``config/viewpoints.yaml`` on ``exploration/viewpoints``.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    """Return the live_map node, and the viewpoint node unless viewpoints:=false."""
    output = os.path.expanduser(LaunchConfiguration('output_dir').perform(context))
    nodes = [Node(
        package='mapping_package', executable='live_map_node.py', name='live_map',
        output='screen',
        parameters=[{
            'output_dir': output,
            'update': LaunchConfiguration('update').perform(context),
        }],
    )]
    if LaunchConfiguration('viewpoints').perform(context).lower() == 'true':
        nodes.append(Node(
            package='mapping_package', executable='viewpoint_node.py', name='viewpoints',
            output='screen'))
    return nodes


def generate_launch_description():
    """Return the launch description: map_server on /prior_map, live_map and viewpoints."""
    launch_dir = os.path.join(get_package_share_directory('mapping_package'), 'launch')
    return LaunchDescription([
        DeclareLaunchArgument(
            'map', default_value='~/premap/prior_map.yaml',
            description='prior_map.yaml written by premap_process.py'),
        DeclareLaunchArgument(
            'output_dir', default_value='~/live_map',
            description='where mapping/save_live_map and Ctrl+C write the live map'),
        DeclareLaunchArgument(
            'update', default_value='true',
            description='false relays the prior map to /map unchanged'),
        DeclareLaunchArgument(
            'viewpoints', default_value='true',
            description='publish the fixed exploration/viewpoints list'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, 'prior_map.launch.py')),
            launch_arguments={'map': LaunchConfiguration('map')}.items()),
        OpaqueFunction(function=_nodes),
    ])
