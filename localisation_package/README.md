# localisation_package

**Owner:** Maryse

Estimates the robot's pose in the world frame. It uses a landmark-based EKF that fuses ZED visual odometry and the IMU.

## Interfaces

Package `car_localization`, executable `localization_node` (node name `localization_node`). Launch it with `ros2 launch car_localization localization.launch.py`, which loads [`config/localization.yaml`](config/localization.yaml) (override with `params_file:=...`).

### Published

| Topic | Type | QoS | Notes |
| --- | --- | --- | --- |
| `localization/pose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | Reliable, volatile, keep last 10 | Pose of `base_link` in `map` at `update_rate_hz`. Covariance is ROS row-major 6 × 6 (x, y, z, roll, pitch, yaw); x, y and yaw come from the EKF, z, roll and pitch are set to 1e6. For the Mission Controller and Navigation (localisation watchdog). |
| `localization/err` | `std_msgs/msg/Float32MultiArray` | Reliable, volatile, keep last 10 | Debug, one per landmark update: `[id, range_err, bearing_err, err_sq, accepted]`. |

### TF

- Broadcasts **`map → odom`** (default `tf_mode: map_to_odom`), computed from the EKF pose and the latest pose on `odom_topic`. Nothing is broadcast until the first odometry message arrives.
- **Never** broadcasts `odom → base_link`: that comes from the odometry source (the ZED wrapper). The ZED wrapper must not also publish `map → odom` (`pos_tracking.publish_map_tf: false`), so that each transform has one publisher.
- `tf_mode: map_to_base` broadcasts `map → base_link` instead, only for setups where nothing else publishes a parent of `base_link`. `tf_mode: none` broadcasts nothing. Any other value stops the node at start-up.

### Subscribed

| Parameter (default) | Type | Use |
| --- | --- | --- |
| `landmark_topic` (`sensor/landmark_observations`) | `std_msgs/msg/Float32MultiArray` | From Perception: flat `[id, range_m, bearing_rad, ...]` from `base_link`, bearing positive to the left. `id` is the ExitClue colour code of the corner-zone sheet. |
| `odom_topic` (`/zed/zed_node/odom`) | `nav_msgs/msg/Odometry` | Measured forward speed for the prediction, and the `odom`-frame pose used for `map → odom`. |
| `vo_topic` (`/zed/zed_node/odom`), if `use_vo` | `nav_msgs/msg/Odometry` | Visual odometry fused as a pose measurement (at most 5 Hz). |
| `imu_topic` (`/zed/zed_node/imu/data`) | `sensor_msgs/msg/Imu` | Yaw rate for the heading, if `use_imu`. Left turn must be positive `angular_velocity.z`. |
| `cmd_vel_topic` (`cmd_vel`) | `geometry_msgs/msg/Twist` | Commanded speed and yaw rate; the steering angle for the bicycle model is `atan(wheelbase * w / v)`. |
| `map_topic` (`/map`) | `nav_msgs/msg/OccupancyGrid` (reliable, transient local) | Only to warn when the estimate lies in an occupied cell. |
| `initialpose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | RViz "2D Pose Estimate": re-initialises the filter. |

### Landmark map and map frame

The map frame is the one in [`mapping_package/config/arena.yaml`](../mapping_package/config/arena.yaml): origin at the red corner of the court, +x along the 6.38 m short wall from red to yellow, +y along the 9.72 m long wall towards green. Landmarks are the centres of the corner-zone sheets, assumed to lie 0.76 m along x by 1.07 m along y. The defaults live in [`car_localization/core/arena.py`](car_localization/core/arena.py) and are repeated in the config:

| id (ExitClue) | Colour | x (m) | y (m) |
| --- | --- | --- | --- |
| 1 | red | 0.38 | 0.535 |
| 2 | blue | 6.00 | 9.185 |
| 3 | green | 0.38 | 9.185 |
| 4 | yellow | 6.00 | 0.535 |

### Parameters

| Parameter | Default (node / config) | Meaning |
| --- | --- | --- |
| `update_rate_hz` | 30.0 / 15.0 | Prediction and publish rate. |
| `global_frame`, `odom_frame`, `base_frame` | `map`, `odom`, `base_link` | Frame names. |
| `tf_mode` | `map_to_odom` | `map_to_odom`, `map_to_base` or `none` (see TF). |
| `start_zone` | `''` | `red`, `yellow`, `blue` or `green`: start at that sheet centre facing into the court (+y from red and yellow, −y from blue and green). Overrides `init_pose`. |
| `init_pose` | `[0.38, 0.535, 1.5708]` | Start pose `[x, y, yaw]` in `map`, used when `start_zone` is `''`. Default: red sheet centre, facing +y. Write floats (`0.0`, not `0`). |
| `init_std` | `[0.2, 0.2, 0.2]` | 1-sigma start uncertainty (m, m, rad). |
| `landmark_ids`, `landmark_x`, `landmark_y` | see the table above | Landmark map as parallel arrays. |
| `wheelbase`, `max_steer` | 0.172 / 0.27 m, 0.6 rad | Bicycle model. Wheelbase still to be measured. |
| `process_noise_std`, `process_noise_yaw` | 0.05, 0.15 | Motion noise per metre travelled. |
| `use_imu`, `gyro_sigma`, `gyro_bias` | false / true, 0.01, 0.0 | Gyro heading. |
| `range_sigma_a`, `range_sigma_b`, `bearing_sigma` | 0.05, 0.01, 0.03 | Landmark noise: `sigma_r = a + b r²`. |
| `gate_chi2`, `min_range`, `max_range` | 9.21, 0.3, 9.0 | Landmark gating. |
| `use_vo`, `vo_sigma_xy`, `vo_sigma_yaw`, `vo_gate_chi2`, `vo_cam_in_base` | true, 0.05, 0.03, 11.34, `[0, 0, 0]` / `[0.175, 0, 0]` | Visual odometry update. |

Example: start from the yellow zone with `ros2 launch car_localization localization.launch.py` and a params file that sets `start_zone: yellow`, or run `ros2 run car_localization localization_node --ros-args -p start_zone:=yellow`.

### Simulation and tests

- `ros2 launch car_localization sim_localization.launch.py` runs the filter against `sim_car`, a simulated car driving circles on the court.
- `cd localisation_package && python3 -m pytest test/test_ekf_core.py test/test_arena.py` runs the filter and landmark-map tests without ROS (numpy, pytest and PyYAML only).
- `test/test_pose_contract_launch.py` is a `launch_testing` test of the `localization/pose` contract; it needs a built workspace (`colcon test --packages-select car_localization`).

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for frame and delivery conventions.

