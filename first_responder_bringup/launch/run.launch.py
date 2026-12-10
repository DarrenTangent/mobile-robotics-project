"""
Run phase: the whole robot stack in one launch.

    ros2 launch first_responder_bringup run.launch.py \\
        map:=~/premap/run2/prior_map.yaml weights:=/abs/path/best.pt start_zone:=red

Each piece has a bool toggle (default true), for example ``perception:=false``:

    zed           first_responder_bringup zed.launch.py (ZED, odom -> zed_camera_link -> base_link)
    mapping       mapping_package live_map.launch.py (map:=prior_map.yaml)
    localization  car_localization localization_node (map -> odom, localization/pose)
    perception    yolo_perception perception.launch.py (weights:=...)
    navigation    first_responder_navigation navigation.launch.py (start_zone:=...)
    mission       mission_control mission_controller
    dashboard     mission_control dashboard.launch.py
    car_control   car_control car_control.launch.py

A package is looked up only when its toggle is on, so a machine without, say,
yolo_perception can still launch the rest with ``perception:=false``.

``namespace`` is the robot namespace for every package except the ZED wrapper
(its topics are used as absolute /zed/zed_node/... names) and TF.
Arguments of the included files not declared here (cam_x, camera_model,
debug_image, host, ...) pass through: ``ros2 launch ... cam_x:=0.18``.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

TOGGLES = (
    ('zed', 'ZED wrapper and the base_link transform (zed.launch.py)'),
    ('mapping', 'mapping_package live_map.launch.py: /prior_map and /map'),
    ('localization', 'car_localization localization_node: map -> odom and localization/pose'),
    ('perception', 'yolo_perception perception.launch.py (needs weights)'),
    ('navigation', 'first_responder_navigation navigation.launch.py (needs start_zone)'),
    ('mission', 'mission_control mission_controller'),
    ('dashboard', 'mission_control dashboard.launch.py'),
    ('car_control', 'car_control car_control.launch.py (joy + car_control_test)'),
)


def include(package, launch_file, launch_arguments=None):
    """Include <package share>/launch/<launch_file>; the package is looked up now."""
    path = os.path.join(get_package_share_directory(package), 'launch', launch_file)
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(path),
        launch_arguments=(launch_arguments or {}).items())


def _setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    def on(name):
        return arg(name).strip().lower() in ('true', '1', 'yes')

    namespace = arg('namespace').strip().strip('/')

    def in_namespace(actions):
        # PushRosNamespace only when a namespace is given: pushing '' is not a no-op on Foxy.
        return GroupAction(([PushRosNamespace(namespace)] if namespace else []) + actions)

    missing = []
    if on('perception') and not arg('weights'):
        missing.append('weights:=/abs/path/to/weights (or perception:=false)')
    if on('navigation') and not arg('start_zone'):
        missing.append('start_zone:=red|blue|green|yellow (or navigation:=false)')
    if missing:
        raise RuntimeError('run.launch.py needs ' + ' and '.join(missing))

    actions = []
    if on('car_control'):
        # car_control.launch.py sets ROS_DOMAIN_ID to '' (domain 0) for the
        # micro-ROS agent.  Put every node of this launch on the same domain.
        actions.append(SetEnvironmentVariable(name='ROS_DOMAIN_ID', value=''))

    if on('zed'):
        actions.append(include('first_responder_bringup', 'zed.launch.py'))

    if on('mapping'):
        actions.append(in_namespace([
            include('mapping_package', 'live_map.launch.py', {'map': arg('map')})]))

    if on('localization'):
        params = arg('localization_params') or os.path.join(
            get_package_share_directory('car_localization'), 'config', 'localization.yaml')
        actions.append(in_namespace([Node(
            package='car_localization',
            executable='localization_node',
            name='localization_node',   # must match the key in localization.yaml
            output='screen',
            parameters=[params],
        )]))

    if on('perception'):
        actions.append(include('yolo_perception', 'perception.launch.py', {
            'weights': arg('weights'),
            'namespace': namespace,
        }))

    if on('navigation'):
        actions.append(include('first_responder_navigation', 'navigation.launch.py', {
            'start_zone': arg('start_zone'),
            'namespace': namespace,
        }))

    if on('mission'):
        mission_params = [arg('mission_params')] if arg('mission_params') else []
        actions.append(in_namespace([Node(
            package='mission_control',
            executable='mission_controller',
            output='screen',
            parameters=mission_params,
        )]))

    if on('dashboard'):
        actions.append(include('mission_control', 'dashboard.launch.py',
                               {'namespace': namespace}))

    if on('car_control'):
        actions.append(in_namespace([include('car_control', 'car_control.launch.py')]))

    return actions


def generate_launch_description():
    """Return the launch description: toggles, required inputs and the stack."""
    toggles = [
        DeclareLaunchArgument(name, default_value='true', description='Start ' + text)
        for name, text in TOGGLES
    ]
    return LaunchDescription(toggles + [
        DeclareLaunchArgument(
            'namespace', default_value='',
            description='Robot namespace, the same for every package (not the ZED)'),
        DeclareLaunchArgument(
            'map', default_value='~/premap/prior_map.yaml',
            description='prior_map.yaml written by premap_process.py (mapping)'),
        DeclareLaunchArgument(
            'weights', default_value='',
            description='YOLO weights, absolute path (perception; required when on)'),
        DeclareLaunchArgument(
            'start_zone', default_value='',
            description='Start zone colour red|blue|green|yellow (navigation; required when on)'),
        DeclareLaunchArgument(
            'localization_params', default_value='',
            description='Localisation params file; empty uses '
                        'car_localization/config/localization.yaml'),
        DeclareLaunchArgument(
            'mission_params', default_value='',
            description='Optional params file for mission_controller (zone bounds, exits)'),
        OpaqueFunction(function=_setup),
    ])
