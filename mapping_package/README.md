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
| `mapping_package/config.py` | Loads and validates the two YAML files into frozen dataclasses | Done |
| `config/arena.yaml` | Court size, start zone and heading. Edit per competition day | Done |
| `config/mapping.yaml` | Robot, grid, cloud, wall, landmark, visibility, candidate and ROS settings | Done |
| `test/test_config.py` | Tests for `config.py` and the shipped YAML files | Done |
| `mapping_package/grid.py` | Log-odds occupancy grid: scan integration, free-space carving, free, occupied and unknown masks | Done |
| `test/test_grid.py` | Tests for `grid.py` | Done |
| `mapping_package/io_utils.py` | Atomic writes, hashes, YAML data files, and `raw_grid.npz` save and load | Done |
| `test/test_io_utils.py` | Tests for `io_utils.py` | Done |

Planned, in writing order: `cloud.py`, `premap_builder_node.py`, `walls.py`, `landmarks.py`, `faces.py`, `visibility.py`, `cover.py`, `premap_process.py`, `viewpoint_manager_node.py`.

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

## Configuration

Two files in `config/`. Both are read by `config.py`, which checks every value before anything runs.

| File | Holds | Edit when |
|---|---|---|
| `arena.yaml` | Court length and width, sheet size, start zone colour, heading colour | The court is measured, or the judges change the start zone |
| `mapping.yaml` | Everything else, grouped by section: `robot`, `grid`, `cloud`, `walls`, `landmarks`, `visibility`, `candidates`, `ros` | A part is remeasured, or a threshold needs tuning |

Rules the loader enforces:

- Every key is required. There are no hidden defaults in the code, so the YAML is the single source of truth.
- Unknown keys are rejected, with a suggestion for typos (`resoluton_m` gives "did you mean 'resolution_m'?").
- Duplicate keys are rejected instead of the last one silently winning.
- Booleans, NaN and infinity are rejected for numbers. Whole numbers are accepted for decimal fields.
- Fields that depend on each other are checked together (for example `min_range_m` below `max_range_m`).
- All problems are reported in one error, each with its full key, so one edit-and-retry fixes everything.
- `check_compatible(arena, config)` checks the two files against each other (the grid must cover the court diagonal).

Comments in the YAML mark each value: `[CHECK]` means unverified, measure or confirm it; `[TUNE]` means a starting value to adjust from test data. `court_length_m` and `court_width_m` are placeholders until the court is measured.

```python
from mapping_package.config import load_arena_config, load_mapping_config, check_compatible

arena = load_arena_config('config/arena.yaml')
config = load_mapping_config('config/mapping.yaml')
check_compatible(arena, config)
print(config.grid.resolution_m, arena.start_zone)
```

## Occupancy grid

`LogOddsGrid` in `grid.py` is the map the premap builder fills while you drive. It is square, axis aligned and centred on a point you choose, in one fixed frame (odom during the premap run). Unobserved cells sit at probability 0.5.

| Item | Behaviour |
|---|---|
| Cell indexing | Arrays are `[iy, ix]`. Cell `(ix, iy)` covers `x0 + ix * res` up to the next cell edge, where `origin_xy` is the lower left corner. A point exactly on an edge belongs to the upper cell |
| One scan | Each cell gets at most one hit update and one miss update per scan, however many points land in it, so a dense cloud cannot saturate a cell in one frame |
| Hit and free in one scan | A cell that is hit is never also marked free in the same scan |
| Clamping | Log-odds stay between `p_min` and `p_max`, so a cell can always recover from noise |
| Bad points | Non-finite points, points beyond `max_range_m` and points outside the grid are ignored, never an error |
| Masks | `occupied_mask(p_occupied)` is at or above the threshold, `free_mask(p_free)` is at or below it, `unknown_mask(p_free, p_occupied)` is everything between, including unobserved cells |
| Restoring | `load_log_odds(array)` replaces the stored values (used when loading `raw_grid.npz`). `model`, `half_size_m`, `center_xy` and `origin_xy` report how the grid was built |
| Errors | Bad constructor or argument values raise plain `ValueError` |

```python
from mapping_package.config import load_mapping_config
from mapping_package.geometry import Rigid2D
from mapping_package.grid import LogOddsGrid

config = load_mapping_config('config/mapping.yaml')
grid = LogOddsGrid.from_config(config.grid)           # centred on the odom origin

# One scan: points in the sensor frame, plus T_odom_sensor from TF.
t_odom_sensor = Rigid2D.from_yaw(0.3, tx=1.0, ty=2.0)
grid.integrate_cloud(t_odom_sensor, points_xy, max_range_m=config.cloud.max_range_m)

occupied = grid.occupied_mask(config.grid.p_occupied)   # bool array, [iy, ix]
```

`integrate_scan(sensor_xy, hits_xy, max_range_m=...)` does the same for points already in the grid frame. `integrate_hits_only(hits_xy)` marks hits without carving free space, which suits the floor-level sheet points.

## Data files and raw grid

`io_utils.py` holds the file helpers every later step uses. Every failure is a `DataFileError` that names the file and says what to try.

| Function | Does |
|---|---|
| `atomic_write_bytes(path, data)` | Writes through a temporary file and renames it, so a crash or power loss never leaves half a file. Creates parent folders |
| `array_sha256(array)`, `file_sha256(path)` | Fingerprints used to tie the output files of one premap run together |
| `load_yaml(path)`, `save_yaml(path, data)` | YAML data files (`landmarks.yaml`, `viewpoints.yaml`, reports). `save_yaml` keeps key order and converts numpy values and tuples for you |
| `plain(value)` | The converter behind `save_yaml`: numpy scalars and arrays, tuples and paths become plain YAML types |
| `save_raw_grid(path, grid, frame_id=...)`, `load_raw_grid(path)` | Write and read `raw_grid.npz`. `load_raw_grid` returns a `RawGrid`, and `.to_grid()` rebuilds a `LogOddsGrid` |

`raw_grid.npz` stores the log-odds array and the grid metadata only: frame name, resolution, half size, lower left corner, the four update probabilities, a format version and a hash of the array. It does **not** store a start pose. The start position on competition day can differ from where the premap run began, so the start pose is recorded when a run starts.

`load_raw_grid` refuses the file with a `DataFileError` when:

- the file is missing, truncated, or not a valid archive (pickled objects are never loaded);
- keys are missing or extra (all of them are listed in one error);
- the format version differs from the code, which means re-running `premap_builder`;
- the log-odds do not match the stored hash, meaning the file was edited or corrupted;
- the metadata does not describe a valid grid, for example a resolution that does not fit the array.

```python
from mapping_package.io_utils import load_raw_grid, save_raw_grid

save_raw_grid('premap/raw_grid.npz', grid, frame_id='odom')   # end of the premap run
grid = load_raw_grid('premap/raw_grid.npz').to_grid()          # start of premap_process
```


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
