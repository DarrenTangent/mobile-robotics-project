"""
ZED camera with the robot's TF: odom -> zed_camera_link -> base_link.

    ros2 launch first_responder_bringup zed.launch.py [camera_model:=zed2i]
        [cam_x:=0.175] [cam_z:=0.135] [cam_pitch:=0.0]

Starts zed_wrapper/launch/zed_camera.launch.py (zed-ros2-wrapper 4.0.8) with
``publish_map_tf:=false``, so the ZED publishes odom -> <camera_name>_camera_link
but not map -> odom (Localisation owns that link).

In wrapper 4.0.8 the odometry child frame is hard coded to
``<camera_name>_camera_link`` (the screw hole under the camera): there is no
``pos_tracking.base_frame`` parameter.  So base_link cannot be the odometry
child, and base_link -> zed_camera_link would give zed_camera_link two parents.
Instead this file publishes the static transform zed_camera_link -> base_link,
the inverse of where the camera sits on the car.  The cam_* arguments give
that pose: zed_camera_link in base_link, metres and radians.
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = 'first_responder_bringup'


def _quat_from_rpy(roll, pitch, yaw):
    """Return (x, y, z, w) for fixed-axis roll, pitch, yaw (ROS convention)."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def _rotate(q, v):
    """Rotate vector v by unit quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # t = 2 * (q_vec x v); v' = v + w * t + q_vec x t
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def inverse_transform(xyz, rpy):
    """Return (translation, quaternion) of the inverse of the pose (xyz, rpy)."""
    q = _quat_from_rpy(*rpy)
    q_inv = (-q[0], -q[1], -q[2], q[3])
    t = _rotate(q_inv, xyz)
    return (-t[0], -t[1], -t[2]), q_inv


def _setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    camera_name = arg('camera_name') or 'zed'
    camera_link = camera_name + '_camera_link'
    xyz = tuple(float(arg(n)) for n in ('cam_x', 'cam_y', 'cam_z'))
    rpy = tuple(float(arg(n)) for n in ('cam_roll', 'cam_pitch', 'cam_yaw'))
    t, q = inverse_transform(xyz, rpy)

    actions = []
    if arg('start_zed').lower() == 'true':
        zed_launch = os.path.join(
            get_package_share_directory('zed_wrapper'), 'launch', 'zed_camera.launch.py')
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(zed_launch),
            launch_arguments={
                'camera_model': arg('camera_model'),
                'camera_name': camera_name,
                'publish_tf': 'true',        # odom -> zed_camera_link
                'publish_map_tf': 'false',   # map -> odom is Localisation's
                'publish_urdf': 'true',      # zed_camera_link -> camera_center, optical frames
                'ros_params_override_path': arg('zed_params'),
            }.items(),
        ))

    # static_transform_publisher's positional form "x y z qx qy qz qw parent child"
    # works on Foxy and Humble (Humble prints a deprecation warning).
    actions.append(Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_link_from_camera_tf',
        output='log',
        arguments=['%.6f' % v for v in t + q] + [camera_link, arg('base_frame')],
    ))
    return actions


def generate_launch_description():
    """Return the launch description: ZED wrapper plus zed_camera_link -> base_link."""
    default_overrides = os.path.join(
        get_package_share_directory(PACKAGE), 'config', 'zed_overrides.yaml')
    return LaunchDescription([
        DeclareLaunchArgument(
            'camera_model', default_value='zed2i',
            description='ZED camera_model passed to zed_camera.launch.py'),
        DeclareLaunchArgument(
            'camera_name', default_value='zed',
            description='ZED camera_name: node namespace and frame prefix. Keep "zed": '
                        'other packages use /zed/zed_node/... topics'),
        DeclareLaunchArgument(
            'zed_params', default_value=default_overrides,
            description='ros_params_override_path for the wrapper (loaded last)'),
        DeclareLaunchArgument(
            'start_zed', default_value='true',
            description='false publishes only the base_link transform (wrapper runs elsewhere)'),
        DeclareLaunchArgument(
            'base_frame', default_value='base_link',
            description='Robot base frame (contracts README)'),
        # [CHECK] zed_camera_link (the screw hole under the camera) in base_link.
        # 0.175 m forward: Localisation's vo_cam_in_base.  0.135 m up:
        # mapping.yaml robot.camera_height_m, which is the lens height; on a
        # zed2i the lens (zed_camera_center) is 0.015 m above zed_camera_link,
        # so measure the screw hole height if base_link is on the floor.
        DeclareLaunchArgument('cam_x', default_value='0.175',
                              description='[CHECK] camera forward of base_link, m'),
        DeclareLaunchArgument('cam_y', default_value='0.0',
                              description='[CHECK] camera left of base_link, m'),
        DeclareLaunchArgument('cam_z', default_value='0.135',
                              description='[CHECK] camera above base_link, m'),
        DeclareLaunchArgument('cam_roll', default_value='0.0',
                              description='[CHECK] camera roll in base_link, rad'),
        DeclareLaunchArgument('cam_pitch', default_value='0.0',
                              description='[CHECK] camera pitch in base_link, rad (positive looks down)'),
        DeclareLaunchArgument('cam_yaw', default_value='0.0',
                              description='[CHECK] camera yaw in base_link, rad'),
        OpaqueFunction(function=_setup),
    ])
