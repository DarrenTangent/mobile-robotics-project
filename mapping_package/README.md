# mapping_package

**Owner:** Kiran

Builds the prior map of the arena and tells the mission controller where to look for standees.

- **Phase 1 (premapping):** the robot is driven by hand around the arena before the timed run. The package builds an occupancy grid from the ZED2 point cloud, fits the court walls, finds the coloured corner sheets and obstacles, and computes a small set of viewpoints that together see every obstacle face.
- **Phase 2 (autonomous run):** the package publishes the frozen map for Navigation and Localisation, and publishes the viewpoints that still have unseen obstacle faces. Viewpoints drop out as the robot sees their faces.

Standees always lean on obstacles, so searching means seeing every obstacle face from the front, within YOLO's range.

> Status: under construction. Files are added one at a time; the table below lists what exists so far.

## Files

| File | Purpose | Status |
|---|---|---|
| `package.xml`, `CMakeLists.txt` | Package definition, dependencies, install and test rules | Done |
| `mapping_package/__init__.py` | Marks the pure-Python library | Done |

Planned, in writing order: `errors.py`, `geometry.py`, `config.py`, `grid.py`, `io_utils.py`, `cloud.py`, `premap_builder_node.py`, `walls.py`, `landmarks.py`, `faces.py`, `visibility.py`, `cover.py`, `premap_process.py`, `viewpoint_manager_node.py`.

## Design rule

Only the two `scripts/*_node.py` files import `rclpy`. Everything in `mapping_package/` is plain Python and numpy, so it can be tested without ROS running.

## Interfaces

| Endpoint | Type | Direction |
|---|---|---|
| `/map` | `nav_msgs/OccupancyGrid`, transient local | `nav2_map_server` to Nav2 and Localisation |
| `exploration/viewpoints` | `geometry_msgs/PoseArray`, reliable, transient local, depth 1 | `viewpoint_manager` to Mission Controller. Unordered, only shrinks during a run, empty means search finished |
| `mapping/reset_coverage` | `std_srvs/Trigger` | Mission Controller to `viewpoint_manager`, called when an autonomous run starts |
| `landmarks.yaml` | File | Phase 1 output read by Localisation |

## Build and test

From the repository root, inside the ROS 2 Humble environment:

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths mapping_package --ignore-src -y
colcon build --packages-select mapping_package --symlink-install
source install/setup.bash
colcon test --packages-select mapping_package && colcon test-result --verbose
```

## Troubleshooting

Filled in as each file is added.
