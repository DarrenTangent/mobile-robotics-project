# mapping_package

**Owner:** Kiran

Builds a 2D probabilistic occupancy grid of the arena from the ZED 2 sensor data.

## Interfaces with the Navigation Stack

- Publishes `/map` (`nav_msgs/OccupancyGrid`). The Navigation global costmap uses it as its static layer.
- Unknown cells must stay marked unknown (`-1`), because Navigation will not plan through unknown space.

_Owner: please add setup, nodes and topics._
