from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # sim_car publishes its odometry on robot_odom (odom == map, no VO or
    # IMU), so point the filter there for the map -> odom TF. Both start at
    # the same pose (sim_car's default start, mid-court).
    return LaunchDescription([
        Node(package='car_localization', executable='localization_node',
             parameters=[{'landmark_topic': 'sim/landmarks',
                          'odom_topic': 'robot_odom',
                          'use_vo': False,
                          'use_imu': False,
                          'tf_mode': 'map_to_odom',
                          'init_pose': [3.5, 5.0, 0.0]}],
             output='screen'),
        Node(package='car_localization', executable='sim_car',
             output='screen'),
    ])
