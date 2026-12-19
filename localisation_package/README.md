# localisation_package

**Owner:** Maryse

Estimates the car's pose in the world frame, using an Extended Kalman Filter. It publishes the pose alongside its covariance. The packages uses data from Mapping, Navigation and the YOLO model package through `/map` and `sensor/landmark_observations`.

## Contents

| Folder | What it holds |
| --- | --- |
| [car_localization/] | Contains all the logic pertaining to the localization calculation. The main node is in `localization_node.py` with the the sensor and motion models reside in the [core/] subfolder |
| [config/] | Contains the yaml file in which default parameters and other configuration values are taking from |
| [test/] | Contains the test files used to simulate the package using simulated values |

## Interfaces

- Publishes `localization/pose` (`geometry_msgs/msg/PoseWithCovarianceStamped`) for the Mission Controller and Navigation. The message carries the pose of `base_link`, its covariance, and the estimate timestamp in `map`. Navigation uses the covariance to stop the car if uncertainty gets too high.
- Publishes `localization/err` (`std_msgs/msg/Float32MultiArray`) to monitor the error calculated by the EKF.
- Publishes TF `map -> odom` for nodes that needs `map -> odom -> base_link -> camera`. 

- Subscribes to `sensor/landmark_observations` (`std_msgs/msg/Float32MultiArray`) from Perception: `[id, range, bearing, ...]` from `base_link`, ids 1 to 4 (RED, BLUE, GREEN, YELLOW).
- Subscribes to `/zed/zed_node/odom` (`nav_msgs/msg/Odometry`): ZED visual odometry, used as relative motion between steps.
- Subscribes to `/zed/zed_node/imu/data` (`sensor_msgs/msg/Imu`): the gyro for heading, when `use_imu` is true.
- Subscribes to `/zed/zed_node/point_cloud/cloud_registered` (`sensor_msgs/msg/PointCloud2`): the court walls for the wall update. Needs the TF from `base_link` to the cloud frame.
- Subscribes to `cmd_vel` (`geometry_msgs/msg/Twist`): the fallback motion model (speed and steering) when the ZED is not providing motion.
- Subscribes to `/map` (`nav_msgs/msg/OccupancyGrid`, transient local). It is only used to warn when the estimate lies in an occupied cell; the filter does not use it for updates.
- Subscribes to `initialpose` (`geometry_msgs/msg/PoseWithCovarianceStamped`): RViz "2D Pose Estimate" re-initialises the filter.

## How it works
 
Depending on the data available, different motion and sensor models are used to ensure that the car is able to localize no matter what information it has.
 
**Predict** (timer, `update_rate_hz`). The increment is chosen in this order:
 
1. ZED odometry delta as motion (`vo_as_motion`), converted from the camera frame to `base_link` with `vo_cam_in_base`. The yaw increment is replaced by the gyro when `use_imu` is true and the gyro stream is healthy.
2. Gyro heading plus wheel speed (`IMUMotionModel`). (Turned off in the final run of the car)
3. Base Motion model from `cmd_vel` (`BaseMotionModel`).
 
A small covariance floor is added every step so the covariance cannot collapse while stationary. The gyro bias was also tested while the car is stopped.
 
**Update** (whenever data arrives):
 
| Sensor model | Measurement | Notes |
| --- | --- | --- |
| `LandmarkSensorModel` | Range and bearing to a coloured sheet | Known sheet centres in `map`, chi-squared gate, range band `min_range` to `max_range`, bearing innovation wrapped to [-pi, pi], updates skipped within 0.05 m of a landmark. |
| `WallSensorModel` | ZED point cloud against the three solid walls (x = 0, x = court width, y = court length) | Point-to-line update. The glass wall (y = 0) is ignored. Large corrections are rejected so the filter cannot snap to the 180 degree mirror pose. A single wall corrects distance and heading only. |
| `VOSensorModel` | ZED pose as an absolute pose (optional) | Off by default (`use_vo: false`). Do not enable it together with `vo_as_motion`, or the same data counts twice. |
 
After any accepted landmark or wall correction, the VO anchor is shifted by the same correction (`apply_correction`), so a later VO pose update does not pull the state back.
 
## Parameters
 
All parameters are declared in the node with defaults, and `config/localization.yaml` overrides them. The yaml's top-level key must be the node name, `localization_node:`, or every value in it is silently ignored.
 
| Group | Parameters | Meaning |
| --- | --- | --- |
| Start | `init_pose`, `init_std` | Start pose `[x, y, yaw]` in `map` and 1-sigma uncertainty. **Set `init_pose` to where the car actually starts, every run.** A wrong start with a tight `init_std` makes the gate reject the corrections that would fix it. (Used in case initial pose is not received) |
| Dynamics | `wheelbase`, `max_steer`, `process_noise_std`, `process_noise_yaw` | Used by the base motion model fallback. `wheelbase` is 0.27 m. `max_steer` is 0.54 rad, derived from a measured turning diameter of 0.9 m assuming the rear axle midpoint traces the circle; measure the wheel angle at full lock to confirm. |
| ZED motion | `vo_as_motion`, `vo_cam_in_base`, `min_sigma`, `noise_scale` | `vo_cam_in_base` is the camera pose in `base_link` as `[x, y, yaw]` in metres and radians (+x forward, +y left). It is `[0.27, 0.0, 0.0]`: the ZED odometry tracks `zed_camera_link`, 0.27 m ahead of `base_link`, and setting it to zero puts `base_link` 0.27 m off in the TF. `min_sigma` is a noise rate in m (rad) per sqrt(second); the current 0.005 has not been retuned and should be set from a parked run. |
| Gyro | `use_imu`, `gyro_sigma`, `gyro_bias` | rad/s. Measured on the car: `gyro_sigma` 0.0015, `gyro_bias` about -3e-6. Turning left must give positive `angular_velocity.z`. |
| Landmarks | `landmark_ids`, `landmark_x`, `landmark_y`, `range_sigma_a/b`, `bearing_sigma`, `gate_chi2`, `min_range`, `max_range` | Sheet centres in `map`. Range sigma is `a + b * r^2`. |
| Walls | `use_walls`, `cloud_topic`, `court_width`, `court_length`, `wall_sigma`, `wall_inflation`, `wall_gate`, `wall_min_points`, `wall_rate_hz`, `wall_max_range` | Raise `wall_inflation` if the walls pull the pose too hard. |
| VO as pose | `use_vo`, `vo_topic`, `vo_sigma_xy`, `vo_sigma_yaw`, `vo_gate_chi2`, `vo_relative` | Only used when `use_vo` is true. |
| Output | `update_rate_hz`, `tf_mode` | `tf_mode` is `map_to_odom` (default), `map_to_base` or `none`. Use `none` if another node owns the transform. |

## Tests
 
From the workspace root:
 
```bash
python3 -m pytest src/mobile-robotics-project/localisation_package/test -v
launch_test src/mobile-robotics-project/localisation_package/test/test_pose_contract_launch.py
```
 
| File | What it checks |
| --- | --- |
| `test/test_ekf_core.py` | Filter maths without ROS: covariance growth and floor, straight-line motion, landmark update and gating, bearing wrap across pi, near-landmark safety, VO anchoring and re-anchoring, IMU integration and bias, wall update (corner, glass ignored, too few points, single wall). |
| `test/test_pose_contract_launch.py` | The real node against `sim_car`: contract QoS, frame is `map`, unit quaternion, valid symmetric covariance, recent and advancing timestamps, publish rate above 10 Hz. |
 
pytest collects the whole launch test as **one** item, so `6 passed` includes it. Run `launch_test` directly to see each method.
 
These tests check the interface and the maths, not accuracy against the real car. The simulated car's odometry is the truth pose, so it has no drift.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for frame and delivery conventions.
 