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
Phase 2: publish the prior map as ``/prior_map`` (transient local).

    ros2 launch mapping_package prior_map.launch.py map:=~/premap/run2/prior_map.yaml

Make the map first with ``ros2 run mapping_package premap_process.py
<raw_grid.npz>``.  Starts nav2_map_server and a lifecycle manager that
activates it.  ``live_map_node.py`` republishes it as ``/map`` for Nav2,
corrected during the run; ``live_map.launch.py`` starts both.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    """Return the map server and its lifecycle manager, with ~ expanded in the map path."""
    map_yaml = os.path.expanduser(LaunchConfiguration('map').perform(context))
    frame = LaunchConfiguration('frame_id').perform(context)
    return [
        Node(
            package='nav2_map_server', executable='map_server', name='map_server',
            output='screen',
            parameters=[{'yaml_filename': map_yaml, 'frame_id': frame,
                         'topic_name': '/prior_map'}],
        ),
        Node(
            package='nav2_lifecycle_manager', executable='lifecycle_manager',
            name='lifecycle_manager_map', output='screen',
            parameters=[{'autostart': True, 'node_names': ['map_server']}],
        ),
    ]


def generate_launch_description():
    """Return the launch description: map_server plus its lifecycle manager."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'map', default_value='~/premap/prior_map.yaml',
            description='prior_map.yaml written by premap_process.py'),
        DeclareLaunchArgument(
            'frame_id', default_value='map',
            description='Frame of /map; must match ros.map_frame in mapping.yaml'),
        OpaqueFunction(function=_nodes),
    ])
