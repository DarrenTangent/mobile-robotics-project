# mapping_package

**Owner:** Kiran

Builds a 2D probabilistic occupancy grid of the arena from the ZED 2 sensor data.

## Interfaces

- Publishes `/map` (`nav_msgs/msg/OccupancyGrid`) in `map` for Navigation’s global costmap. Unknown cells stay marked `-1`.
- Publishes `exploration/viewpoints` (`geometry_msgs/msg/PoseArray`) in `map` for the Mission Controller. Each message is the full set of candidate poses, including the heading for each camera view. An empty array clears the set.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for delivery conventions.

_Owner: please add setup, nodes and topics._
