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
| `mapping_package/errors.py` | Shared error types with a fixed message, context and hint layout | Done |
| `test/conftest.py`, `test/test_errors.py` | Test setup (imports from source, no build needed) and the errors tests | Done |
| `mapping_package/geometry.py` | Angles, quaternions, 2D poses and rigid transforms | Done |
| `test/test_geometry.py` | Tests for `geometry.py` | Done |

Planned, in writing order: `config.py`, `grid.py`, `io_utils.py`, `cloud.py`, `premap_builder_node.py`, `walls.py`, `landmarks.py`, `faces.py`, `visibility.py`, `cover.py`, `premap_process.py`, `viewpoint_manager_node.py`.

## Errors

Every deliberate error derives from `MappingError`, so `except MappingError` catches them all. Each prints the same way:

```
WallFitError: only 2 walls found (need 3)
  step: walls | inliers: [412, 388] | threshold_m: 0.05
  Hint: drive closer to the front wall, or raise wall_ransac_threshold_m
```

| Error | Raised when |
|---|---|
| `ConfigError` | A config file has a missing, mistyped or out-of-range value. Lists every problem at once |
| `DataFileError` | A data file is missing, corrupt, or from a different premap run |
| `WallFitError` | The court walls were not found, or are in the wrong place |
| `LandmarkError` | A corner sheet is missing or ambiguous, or the frame cannot be set |
| `CoverageError` | No usable viewpoint candidates, or too many faces nothing can see |

Writing code: `raise WallFitError('message', hint='what to try', step='walls', inliers=n)`. To add detail while an error travels up, use `raise exc.add_context(step='walls')`. For logs, `exc.short()` gives a single line and `exc.signature` identifies repeats.

## Geometry conventions

All code in the package follows these, so values can be passed between modules without conversion.

| Topic | Convention |
|---|---|
| Angles | Radians. `wrap_angle` returns values in [-pi, pi] |
| Quaternions | Order (x, y, z, w), as in ROS messages. An all-zero quaternion raises `ValueError` (ROS messages default to it, so it usually means an unset field) |
| `Rigid2D` | The transform `T_parent_child`. `T.apply(points)` takes points in the child frame and returns them in the parent frame. `points` has shape `(..., 2)` |
| `T.compose(U)` or `T @ U` | Applies `U` first, then `T` |
| Quarter turns | `Rigid2D.from_quarter_turns(k)` is exact (no rounding error), so use it for the 90-degree alignment to the judges' frame |
| Errors | `geometry` raises plain `ValueError`. The calling node adds the file, topic or step context |
 
Typical use:

```python
from mapping_package.geometry import Rigid2D, nearest_quarter_turn

k, residual = nearest_quarter_turn(heading_rad)        # k in 0..3, residual in [-pi/4, pi/4]
to_judges = Rigid2D.from_quarter_turns(k).compose(shift)
points_in_judges_frame = to_judges.apply(points_xy)    # shape (N, 2)
```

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
