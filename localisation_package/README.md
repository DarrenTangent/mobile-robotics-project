# localisation_package

**Owner:** Maryse

Estimates the robot's pose in the world frame. It uses a landmark-based EKF that fuses ZED visual odometry and the IMU.

## Interfaces

- Publishes `localization/pose` (`geometry_msgs/msg/PoseWithCovarianceStamped`) for the Mission Controller and Navigation. The message carries the pose of `base_link`, its covariance, and the estimate timestamp in `map`. Navigation uses the covariance to stop the car if uncertainty gets too high.
- Provides the TF chain `map → odom → base_link` for Nav2. Which node broadcasts each link is **TBD**.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for frame and delivery conventions.

_Owner: please add setup, nodes and topics._
