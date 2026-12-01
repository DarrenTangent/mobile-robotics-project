# localisation_package

**Owner:** Maryse

Estimates the robot's pose in the world frame. It uses a landmark-based EKF that fuses ZED visual odometry and the IMU.

## Interfaces with the Navigation Stack

- Provides the robot pose and TF that Nav2 needs: `map → odom → base_link`. Which node broadcasts each link is **TBD**.
- Navigation watches the pose covariance and stops the car if uncertainty gets too high.

_Owner: please add setup, nodes and topics._
