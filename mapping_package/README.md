# mapping_package

**Owner:** Kiran

Builds the prior map of the arena and tells the mission controller where to look for standees.

- **Phase 1 (premapping):** the robot is driven by hand around the arena before the timed run. The package builds an occupancy grid from the ZED 2i point cloud, records where the YOLO model sees the coloured corner sheets, fits the court walls, finds the obstacles, and computes a small set of viewpoints that together see every obstacle face and every stretch of the court walls.
- **Phase 2 (autonomous run):** the package publishes the frozen map for Navigation and Localisation, and publishes the viewpoints that still have unseen obstacle faces. Viewpoints drop out as the robot sees their faces.

> Status: under construction. Files are added one at a time; the table below lists what exists so far.

## Interfaces

- Publishes `/map` (`nav_msgs/msg/OccupancyGrid`) in `map` for Navigation’s global costmap. Unknown cells stay marked `-1`.
- Publishes `exploration/viewpoints` (`geometry_msgs/msg/PoseArray`) in `map` for the Mission Controller. Each message is the full set of candidate poses, including the heading for each camera view. An empty array clears the set.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for delivery conventions.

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
| `config/mapping.yaml` | Robot, grid, cloud, sheet, wall, landmark, visibility, candidate and ROS settings | Done |
| `test/test_config.py` | Tests for `config.py` and the shipped YAML files | Done |
| `mapping_package/grid.py` | Log-odds occupancy grid: scan integration, free-space carving, free, occupied and unknown masks | Done |
| `test/test_grid.py` | Tests for `grid.py` | Done |
| `mapping_package/io_utils.py` | Atomic writes, hashes, YAML data files, and `raw_grid.npz` save and load | Done |
| `test/test_io_utils.py` | Tests for `io_utils.py` | Done |
| `mapping_package/cloud.py` | Filters one camera frame into obstacle points | Done |
| `test/test_cloud.py` | Tests for `cloud.py` | Done |
| `mapping_package/cloud_msg.py` | Reads x, y, z out of `PointCloud2` bytes, without `sensor_msgs_py` (not on Foxy) | Done |
| `test/test_cloud_msg.py` | Tests for `cloud_msg.py` | Done |
| `mapping_package/premap.py` | `PremapRecorder`: levels each frame with TF, keeps obstacle points, fills the grid, saves `raw_grid.npz`; `occupancy_values` turns the grid into `OccupancyGrid` cells | Done |
| `test/test_premap.py` | Tests for `premap.py` | Done |
| `scripts/premap_builder_node.py` | Phase 1 node: feeds the ZED cloud and TF to `PremapRecorder`, publishes a live grid preview, saves on request or Ctrl+C | Done, not yet run on ROS |
| `launch/premap.launch.py` | Starts `premap_builder`, and RViz with `rviz:=true` | Done, not yet run on ROS |
| `config/premap.rviz` | RViz layout for the premap drive: grid preview, TF, ZED cloud (off by default), top-down view of `odom` | Done, not yet opened in RViz |
| `mapping_package/viewpoints.py` | Obstacle and wall faces from an occupancy grid, candidate poses, visibility, greedy cover | Done |
| `test/test_viewpoints.py`, `test/test_viewpoint_node.py` | Tests for `viewpoints.py`, and the node against the topic contract (skipped without rclpy) | Done |
| `scripts/viewpoint_node.py` | Run node: publishes the fixed list in `config/viewpoints.yaml` (or plans from `/map`) on `exploration/viewpoints`. Started by `live_map.launch.py` | Done, not yet run on ROS |

Planned, in writing order: `walls.py`, `landmarks.py`, `faces.py`, `visibility.py`, `cover.py`, `premap_process.py`, `viewpoint_manager_node.py`.

## Viewpoints

`viewpoint_node.py` (node name `viewpoints`) publishes the poses the Mission Controller drives to on `exploration/viewpoints` (`geometry_msgs/PoseArray`, reliable, transient local, depth 1) in `ros.map_frame`. Each pose is a stopping position of `base_link` with the camera heading as a yaw quaternion; every message is the full set.

**Fixed list (default).** The node reads [`config/viewpoints.yaml`](config/viewpoints.yaml) once at startup, publishes it once, and never changes it during the run, even when `live_map` updates `/map` (the node does not subscribe to `/map`). The list was made from the arena map with `viewpoints.py`, keeping only poses the car can drive into and back out of from every start zone under Navigation's Foxy settings (forward only, turning radius 0.45 x 1.15 m, zones passable), with the camera 0.27 m ahead of `base_link` (`robot.camera_x_m`). It was made from the second arena map (`arena_map_v2`) and must also see the court walls (`candidates.wall_face_length_m`), picked as the fewest poses (exact set cover) and checked leg by leg with Navigation's Smac model (12 starts: each zone centre facing the court centre or along either wall). It has 44 poses covering all 103 wall faces and all 93 obstacle faces. The last two (42 and 43) are in the narrow corridor beside the box at (5.25, 5.75) and are the only poses that see its 2 faces towards the right wall; they are kept although the planner often fails to reach them. Point the `viewpoints_file` parameter at another file to use a different list; a bad file stops the node with an error.

**Planned from `/map`** (`viewpoints_file:=''`). The node subscribes to `/map` (reliable, transient local, depth 1) and plans with `viewpoints.py` at most `ros.update_rate_hz` times a second when the obstacles changed. A map with no obstacles gives an empty array, which clears the set. The node publishes only when the poses change, and unchanged poses stay bit-identical, so the controller's list of visited viewpoints still matches. If planning fails (`CoverageError`), it logs the error and the last set stays.

`live_map.launch.py` starts it; `viewpoints:=false` leaves it out. Standalone: `ros2 run mapping_package viewpoint_node.py` (parameters `viewpoints_file`, `mapping_config`, `arena_config`, default the installed files).

How `viewpoints.py` plans, on the map as `live_map_node` publishes it (100 occupied, 0 free, -1 unknown):

| Step | Rule | Settings |
|---|---|---|
| Obstacles | Each 8-connected occupied blob inside the court (from `arena.yaml`; the walls lie outside it) becomes its smallest rectangle, as in `live_map.py`. Smaller blobs are noise | `landmarks.min_obstacle_area_m2` |
| Faces | Each side is cut into equal faces about this long, with outward normals. A face whose outside is mostly occupied or outside the court (flush with a wall or another box) is dropped | `candidates.face_length_m` |
| Wall faces | The four court walls are cut the same way into faces facing into the court (`Face.obstacle` is `WALL`, -1), after the obstacle faces. A wall face with a box flush against it is dropped. 0 leaves the walls out | `candidates.wall_face_length_m` |
| Candidates | Positions on a lattice anchored at the map origin, in free cells (not unknown), at least the car radius plus margin from every occupied cell and wall, each with evenly spaced headings from 0. The camera sits at `camera_x_m`, `camera_y_m` from the pose | `candidates.spacing_m`, `candidates.n_headings`, `robot.radius_m`, `robot.clearance_margin_m`, `robot.camera_x_m`, `robot.camera_y_m` |
| Seen | Points 10, 50 and 90 % along the face are all within range, inside half the field of view less the margin, and in clear line of sight on the grid (occupied cells block, unknown cells do not); the sight line to the middle is within the incidence limit of the normal | `visibility.yolo_range_m`, `hfov_deg`, `fov_margin_deg`, `max_incidence_deg` |
| Cover | Greedy set cover: take the pose that sees the most faces not yet covered (ties: lowest candidate index, positions by y then x, then heading), until every face some pose sees is covered | |
| Blind faces | Faces no pose sees. More than this fraction of all faces raises `CoverageError` naming the obstacles; fewer are reported in the plan and skipped | `candidates.max_blind_fraction` |

```python
from mapping_package.viewpoints import plan_for_arena

plan = plan_for_arena(values, 0.05, (-0.5, -0.5), arena, config)   # values: int8 [iy, ix]
print(plan.summary())
for vp in plan.viewpoints:
    print(vp.x, vp.y, vp.yaw, vp.faces)
```

The output depends only on the map and the two YAML files. On a court-sized map with three boxes it plans in about 40 ms on a development machine (not measured on the Jetson).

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
| `CoverageError` | Too many faces (obstacle or wall) no viewpoint candidate can see (including no candidates at all) |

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
| `mapping.yaml` | Everything else, grouped by section: `robot`, `grid`, `cloud`, `sheets`, `walls`, `landmarks`, `visibility`, `candidates`, `ros` | A part is remeasured, a threshold needs tuning, or the YOLO class names change |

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

`integrate_scan(sensor_xy, hits_xy, max_range_m=...)` does the same for points already in the grid frame. `integrate_hits_only(hits_xy)` marks hits without carving free space.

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

## How the files fit together

Solid boxes are built and tested. Dashed boxes are planned, following the agreed design.

```mermaid
flowchart TD
    config["config.py<br/>reads the two YAML files"]
    geometry["geometry.py<br/>angles and 2D transforms"]
    errors["errors.py<br/>errors with hints"]
    grid["grid.py<br/>log-odds occupancy map"]
    io["io_utils.py<br/>save and load files"]
    cloud["cloud.py<br/>obstacle points from a frame"]
    msg["cloud_msg.py<br/>reads PointCloud2 bytes"]
    premap["premap.py<br/>PremapRecorder"]
    builder["premap_builder_node.py<br/>Phase 1: drive and record"]
    raw[("raw_grid.npz")]
    process["premap_process<br/>walls, landmarks, faces, cover"]
    out[("prior_map, landmarks.yaml,<br/>viewpoints.yaml")]
    manager["viewpoint_manager_node.py<br/>Phase 2: tracks unseen faces"]

    config --> grid
    geometry --> grid
    config --> cloud
    errors --> io
    grid --> io
    geometry --> premap
    cloud --> premap
    grid --> premap
    io --> premap
    msg --> builder
    premap --> builder
    builder --> raw
    raw --> process
    process --> out
    out --> manager

    classDef built fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    classDef planned fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A,stroke-dasharray:5 4
    class config,geometry,errors,grid,io,cloud,msg,premap,builder,raw built
    class process,out,manager planned
```

Only the two `*_node.py` files talk to ROS. Everything else is plain Python and numpy, so it is tested without ROS running.

| File | What it does | Takes in | Gives out |
|---|---|---|---|
| `errors.py` | One error family (`ConfigError`, `DataFileError`, `WallFitError`, `LandmarkError`, `CoverageError`) that always prints message, context and hint the same way | A message, a hint and context values | An exception that names the file or step and says what to try |
| `geometry.py` | Angle wrapping, quaternions, 2D poses and `Rigid2D` transforms, including exact quarter turns | Angles, quaternions, poses, points | Wrapped angles, transforms, moved points |
| `config.py` | Loads and checks `arena.yaml` and `mapping.yaml`, reporting every problem at once | The two YAML files | Frozen settings objects (`config.grid`, `config.cloud`, ...), or one `ConfigError` |
| `grid.py` | The map built while driving: free space is carved along each ray, hits mark cells occupied | A scan (hit points and sensor position) | Occupancy probabilities and free, occupied and unknown masks |
| `io_utils.py` | Safe file writing, hashes, YAML data files, and `raw_grid.npz` save and load | Paths, data, a grid | Files on disk, or a `RawGrid` that rebuilds a `LogOddsGrid` |
| `cloud.py` | Turns one camera frame into obstacle points: everything at or above `obstacle_z_min_m`, with no upper limit | Points `(N, 3)`, the `cloud` settings, camera height | Obstacle x, y points and counts |
| `cloud_msg.py` | Reads x, y, z from the raw bytes of a `PointCloud2` (float32 fields, any point step, row padding, either byte order) | The message's data and field list | Points `(N, 3)`, NaN kept |
| `premap.py` | `PremapRecorder`: per frame, levels the points with the TF rotation, keeps obstacle points with `cloud.py`, and integrates them into the grid with one ray per hit cell | Points `(N, 3)` in the camera frame, `T_odom_camera` | The grid, per-frame counts, `OccupancyGrid` cell values, `raw_grid.npz` |
| `premap_builder_node.py` | Phase 1. Runs while you drive: passes each ZED cloud and its TF to `PremapRecorder`, publishes a live preview, saves on request or Ctrl+C. No sheet detection yet | ZED 2i `PointCloud2`, TF | `mapping/premap_grid` preview, `raw_grid.npz` |
| `walls.py`, `landmarks.py`, `faces.py`, `visibility.py`, `cover.py` (planned) | Fit the court walls, find sheets and obstacles, cut obstacles into faces, test what can be seen from where, pick the fewest viewpoints that cover every face | The grid and the settings | Walls, landmarks, faces, viewpoints |
| `premap_process.py` (planned) | Command-line tool run after driving. Chains the five modules above and aligns the map to the judges' frame | `raw_grid.npz`, both YAML files | `prior_map.yaml` and `.pgm`, `landmarks.yaml`, `viewpoints.yaml`, a report |
| `viewpoint_manager_node.py` (planned) | Phase 2. Every 0.2 s checks which faces have been seen and publishes the viewpoints that remain | The Phase 1 files, robot pose | `exploration/viewpoints`, the `mapping/reset_coverage` service |

## Point cloud filtering

`cloud.py` expects points in a camera-level frame: origin at the camera, z up, no tilt. `PremapRecorder` makes this frame by rotating each cloud with the full rotation of `T_odom_camera` from TF, so x and y point along odom's axes. Height above the floor is `z + camera_height_m`, so a wrong camera height shifts every height. The camera's odom z is not used, so slow vertical odom drift does not change which points are obstacles. Levelling assumes the ZED odom frame is gravity aligned (unverified).

| Step | Rule | Setting |
|---|---|---|
| 1 | Keep every Nth point | `cloud.stride` |
| 2 | Drop NaN and infinite points (the ZED marks invalid depth with NaN) | |
| 3 | Drop points nearer or farther than the range limits (straight-line distance from the camera, edges kept) | `min_range_m`, `max_range_m` |
| 4 | Obstacle point: height at or above the limit. No upper limit, because the map is 2D and anything above the floor blocks the car | `obstacle_z_min_m` |

Known risk of having no upper limit: a low ceiling, light or overhead fitting in view becomes a phantom obstacle. Check the first premap for occupied cells where nothing stands on the floor.

## Recording a premap

Start the ZED wrapper, then the builder, then drive slowly around the whole court:

```bash
ros2 launch zed_wrapper zed_camera_launch.py camera_model:=zed2i
ros2 launch mapping_package premap.launch.py output_dir:=~/premap rviz:=true
```

### Watching the grid in RViz

The node publishes the grid on `mapping/premap_grid` (`nav_msgs/OccupancyGrid`) once a second while frames come in: black is occupied, white free, grey unknown. The topic is reliable and transient local, so RViz shows the latest grid even when opened after the drive started. It is kept off `/map` so it never clashes with Phase 2 or Nav2.

- `rviz:=true` opens RViz with `config/premap.rviz`: fixed frame `odom`, top-down view, the grid, TF, and the ZED cloud (unticked, as it is heavy over Wi-Fi). rviz2 is not a package dependency, so the Jetson does not have to install it.
- To view from a laptop instead, run RViz there with the same `ROS_DOMAIN_ID`: `rviz2 -d $(ros2 pkg prefix mapping_package)/share/mapping_package/config/premap.rviz` (needs the package built on the laptop), or add a Map display by hand: topic `/mapping/premap_grid`, Durability Policy Transient Local, Fixed Frame `odom`.
- Each preview is about 310 KB with the shipped grid (560 x 560 cells). On a weak link, lower the rate with `preview_rate_hz:=0.5`, or turn it off with `preview_rate_hz:=0.0`. Give the rate as a decimal: Humble rejects an integer for a decimal parameter.

What to look for while driving: walls that stay thin and straight (thick or doubled walls mean odom drift or a wrong `robot.camera_height_m`), occupied cells where nothing stands (ceiling or overhead points), and grey gaps behind obstacles still to be driven past.

Save at any time; the node also saves on Ctrl+C if it recorded at least one frame (it never overwrites a file with an empty grid):

```bash
ros2 service call /mapping/save_premap std_srvs/srv/Trigger
```

Check the file:

```bash
python3 -c "from mapping_package.io_utils import load_raw_grid; g = load_raw_grid('$HOME/premap/raw_grid.npz'); print(g.frame_id, g.log_odds.shape)"
```

| Behaviour | Detail |
|---|---|
| Grid frame | `ros.odom_frame`, centred on the odom origin (where the drive started). `grid.half_size_m` must cover the court from there |
| TF | `ros.odom_frame` from the cloud's frame, at the cloud's time stamp. A cloud waits up to `ros.tf_max_age_s` for its TF (retried every 50 ms, at most 3 waiting), then is dropped and counted |
| One ray per hit cell | Obstacle points are grouped by grid cell and free space is carved once per cell, to the cell centre. Same hit cells as one ray per point, about 20 times faster on a court-like ZED frame (synthetic test, development machine: about 26 ms per frame at stride 4; not measured on the Jetson) |
| Floor | Floor points do not clear cells; free space comes only from rays that end on an obstacle. Open floor with nothing behind it stays unknown |
| Status line | Every `ros.status_period_s`: frames, occupied cells, clouds skipped for missing TF or a malformed message, clouds waiting |

## Corner sheets

The coloured corner sheets are found by the team's YOLO model, not from the point cloud. `mapping.yaml` says which YOLO classes are sheets:

```yaml
sheets:
  yolo_classes:            # YOLO class name -> sheet colour
    red_sheet: red
    blue_sheet: blue
    green_sheet: green
    yellow_sheet: yellow
  min_confidence: 0.5
```

- The class names shipped are placeholders. Copy the exact names from the YOLO model.
- Every colour needs at least one class. Several classes may map to one colour. Classes not listed (standees) are ignored.
- Numeric class ids must be quoted (`'0': red`), because the detector reports them as text.
- `config.sheets.colour_of(name)` returns the colour, or `None` for a class that is not a sheet.

Each sheet is averaged over several detections taken from different places during the premap drive. The map origin is the centre of the start sheet, so its accuracy now depends on how well a YOLO box is placed on the map (not yet measured). The heading does not, because the alignment to the judges' frame is an exact quarter turn.

## Design rules

- Only the two `scripts/*_node.py` files import `rclpy`. Everything in `mapping_package/` is plain Python and numpy, so it can be tested without ROS running.
- The code must run on Python 3.8 (ROS 2 Foxy on the Jetson) as well as 3.10 (Humble on the laptop). Not available on 3.8, so not used: `dataclass(slots=True)` and `dataclass(kw_only=True)` (3.10), `functools.cache` (3.9), and `tuple[...]`, `list[...]`, `dict[...]` or `X | Y` anywhere Python evaluates them at run time (aliases, `get_type_hints`). Inside annotations they are fine, because every module starts with `from __future__ import annotations`. `pyrightconfig.json` is set to 3.8 so the editor flags these.
- Imports follow ament's flake8 rules (`google` import order). ament does not know `mapping_package` is this package, so it counts it as third party: `from mapping_package...` lines sort alphabetically with `numpy`, `pytest` and `yaml` (so before them), names inside one import are sorted ignoring case, and `from x import y` sorts with `import x` by module name.

## Interfaces

| Endpoint | Type | Direction |
|---|---|---|
| `mapping/save_premap` | `std_srvs/Trigger` | Anyone to `premap_builder` (Phase 1): writes `raw_grid.npz` |
| `mapping/premap_grid` | `nav_msgs/OccupancyGrid`, reliable, transient local, depth 1 | `premap_builder` to RViz (Phase 1): live preview in `odom`, 100 occupied, 0 free, -1 unknown |
| `/zed/zed_node/point_cloud/cloud_registered` | `sensor_msgs/PointCloud2`, sensor-data QoS | ZED wrapper to `premap_builder` (Phase 1); topic set by `ros.cloud_topic` |
| `/map` | `nav_msgs/OccupancyGrid`, transient local | `nav2_map_server` to Nav2 and Localisation |
| `exploration/viewpoints` | `geometry_msgs/PoseArray`, reliable, transient local, depth 1 | `viewpoints` (`viewpoint_node.py`) to Mission Controller, in `ros.map_frame`. Full snapshot: the fixed list from `config/viewpoints.yaml`, published once (or replanned when `/map` changes with `viewpoints_file:=''`). See [Viewpoints](#viewpoints) |
| `mapping/reset_coverage` | `std_srvs/Trigger` | Mission Controller to `viewpoint_manager`, called when an autonomous run starts |
| `landmarks.yaml` | File | Phase 1 output read by Localisation |

## Build and test

From the repository root, inside the ROS 2 Humble environment (laptop). On the Jetson the same commands work with `foxy` in place of `humble`:

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths mapping_package --ignore-src -y
colcon build --packages-select mapping_package --symlink-install
source install/setup.bash
colcon test --packages-select mapping_package && colcon test-result --verbose
```

`colcon test-result` counts one extra failure for the `unit_tests` wrapper when any test fails; the real failures are listed above it.

Without ROS, from the package folder (needs `numpy`, `pyyaml`, `pytest`; add `uv` for the 3.8 check):

```bash
python3 -m pytest test -q
uv run --python 3.8 --with "numpy==1.17.4" --with "pyyaml==5.3.1" --with "pytest<8" \
    python -m pytest test -q -p no:cacheprovider       # Foxy's Python and Ubuntu 20.04 library versions
```

## Troubleshooting

Rows are added as problems are found. Add the exact message you saw.

| Symptom | Cause | Fix |
|---|---|---|
| Editor reports "unknown symbol" on `from mapping_package import errors` | The outer and inner folders are both named `mapping_package`, so the editor sees a namespace package | Keep `pyrightconfig.json` in the outer package folder (`pythonVersion` 3.8, `include` list) |
| A `ConfigError` header shows `...` and no file name | Not expected: paths are clipped at the start so the file name stays. If it happens, the path limit in `errors.py` was changed | Check `_MAX_PATH_CHARS` (120) and `_MAX_VALUE_CHARS` (80) in `errors.py` |
| `DataFileError: ... do not match their stored hash` | `raw_grid.npz` was edited, or the copy was cut short | Re-run `premap_builder`, or copy the file again |
| `ConfigError: ... cloud.obstacle_z_max_m: unknown key` (or `sheet_z_max_m`, `sheet_max_range_m`, `sheet_hsv`) | `mapping.yaml` is older than the YOLO change | Delete those keys and add the `sheets` section from the shipped file |
| `sheets.yolo_classes: class name 0 must be text` | A numeric YOLO class id is unquoted, so YAML reads it as a number | Quote it: `'0': red` |
| Occupied cells in the premap where nothing stands on the floor | Ceiling or overhead points: there is no upper height limit | Lower `cloud.max_range_m`, or check the camera tilt and `robot.camera_height_m` |
| `colcon test` fails in `flake8` or `pep257` but `pytest` passes | ament has stricter rules (docstring layout D213, two blank lines, import order) | Run `colcon test-result --verbose` and fix the lines it lists. For `I100`/`I101`, see the import rule under Design rules |
| On the Jetson: `TypeError: dataclass() got an unexpected keyword argument 'slots'`, `'type' object is not subscriptable`, or `module 'functools' has no attribute 'cache'` | A 3.9+ feature reached a file Foxy's Python 3.8 runs | Replace it as listed under Design rules, then run the 3.8 test command above |
| `colcon build` fails on a fresh clone: `install DIRECTORY given unknown argument` or a missing `launch` folder | A folder listed in `install(DIRECTORY ...)` is empty, and git does not keep empty folders | List a folder in `CMakeLists.txt` only once it holds a file |
| `premap_builder` status line: `frames 0` and `skipped: no TF` rising | TF from `ros.odom_frame` to the cloud's frame is missing or late | Check `ros2 run tf2_ros tf2_echo odom zed_left_camera_frame`; check `ros.odom_frame` in mapping.yaml; raise `ros.tf_max_age_s` if TF lags |
| `premap_builder` status line: `frames 0`, nothing skipped | No clouds arrive | Check `ros2 topic hz` on `ros.cloud_topic`; the subscription uses sensor-data (best effort) QoS |
| `bad cloud skipped: the cloud has no 'z' field` or `must be one float32` | The cloud topic is not an x, y, z float32 cloud | Point `ros.cloud_topic` at the ZED registered cloud |
| `no frames recorded, nothing saved` on Ctrl+C | Nothing was integrated, so the old `raw_grid.npz` was kept | Fix TF or the topic as above, then record again |
| `rosdep` cannot resolve `tf2_ros_py` on Foxy | Package name differs on Foxy (unverified) | Check `apt-cache policy ros-foxy-tf2-ros-py`; if missing, `tf2_ros` provides the Python module there |
| RViz Map display stays empty, `No map received` | QoS mismatch, wrong fixed frame, or no frames integrated yet | Set the display's Durability Policy to Transient Local and Fixed Frame to `odom`; check the status line shows `frames` rising |
| `viewpoints not updated: CoverageError: N of M obstacle faces cannot be seen from any candidate viewpoint` | Obstacles too close together or to a wall for the car to stand where it sees them, or the map has phantom blobs | Check the map for phantom obstacles; check `robot.radius_m` and `clearance_margin_m`; raise `candidates.max_blind_fraction` to accept the blind faces |
| RViz shows the grid but it jumps or smears while turning | Odom drift, or the cloud's TF stamp does not match its data | Drive slower, especially when turning; check `ros2 run tf2_ros tf2_echo odom zed_left_camera_frame` is smooth |
| `premap_builder` fails to start: `InvalidParameterTypeException` on `preview_rate_hz` | The rate was given as an integer (`preview_rate_hz:=1`) | Give a decimal: `preview_rate_hz:=1.0` |
