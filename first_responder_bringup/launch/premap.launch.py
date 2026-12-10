"""
Premap phase: drive the car by hand while the premap is recorded.

    ros2 launch first_responder_bringup premap.launch.py [output_dir:=~/premap/run3]

Each piece has a bool toggle (default true):

    zed           first_responder_bringup zed.launch.py (ZED, odom -> zed_camera_link -> base_link)
    mapping       mapping_package premap.launch.py with zed:=false (premap_builder)
    mission       mission_control mission_controller (calls mapping/premap_start and _stop)
    dashboard     mission_control dashboard.launch.py
    car_control   car_control car_control.launch.py (joystick driving)

A package is looked up only when its toggle is on.  ``namespace`` is applied to
every package except the ZED wrapper.  Arguments of the included files not
declared here (output_dir, autostart, rviz, cam_x, camera_model, host, ...)
pass through.  The ZED does not publish map -> odom here either; the premap
is recorded in odom.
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
    ('mapping', 'mapping_package premap.launch.py (premap_builder)'),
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

    actions = []
    if on('car_control'):
        # car_control.launch.py sets ROS_DOMAIN_ID to '' (domain 0) for the
        # micro-ROS agent.  Put every node of this launch on the same domain.
        actions.append(SetEnvironmentVariable(name='ROS_DOMAIN_ID', value=''))

    if on('zed'):
        actions.append(include('first_responder_bringup', 'zed.launch.py'))

    if on('mapping'):
        # zed:=false: the wrapper is started above, with map -> odom off.
        actions.append(in_namespace([
            include('mapping_package', 'premap.launch.py', {'zed': 'false'})]))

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
    """Return the launch description: toggles and the premap stack."""
    toggles = [
        DeclareLaunchArgument(name, default_value='true', description='Start ' + text)
        for name, text in TOGGLES
    ]
    return LaunchDescription(toggles + [
        DeclareLaunchArgument(
            'namespace', default_value='',
            description='Robot namespace, the same for every package (not the ZED)'),
        DeclareLaunchArgument(
            'mission_params', default_value='',
            description='Optional params file for mission_controller'),
        OpaqueFunction(function=_setup),
    ])
