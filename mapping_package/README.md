# mapping_package

**Owner:** Kiran

Builds the prior map of the arena, keeps it correct during the run, and tells the mission controller where to look for standees.

- **Phase 1 (premapping):** the robot is driven by hand for one lap of the arena before the timed run. `premap_builder` builds an occupancy grid from the ZED 2i point cloud. `premap_process.py` then fits the court walls, moves the grid into the court frame and writes the prior map.
- **Phase 2 (autonomous run):** `nav2_map_server` publishes the prior map on `/prior_map`. `live_map` republishes it as `/map` for Navigation and corrects the obstacles from the camera. `viewpoints` publishes the poses the Mission Controller drives to on `exploration/viewpoints`.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for delivery conventions.

## Contents

- [Nodes, launch files and tools](#nodes-launch-files-and-tools)
- [ROS interfaces](#ros-interfaces)
- [Quick start](#quick-start)
- [Files](#files)
- [How the files fit together](#how-the-files-fit-together)
- [Recording a premap](#recording-a-premap)
- [Processing the premap](#processing-the-premap)
- [Live map](#live-map)
- [Viewpoints](#viewpoints)
- [Configuration](#configuration)
- [Library notes](#library-notes) (errors, geometry, grid, data files, point cloud filtering)
- [Design rules](#design-rules)
- [Build and test](#build-and-test)
- [Troubleshooting](#troubleshooting)

## Nodes, launch files and tools

| Executable | Node name | Phase | Role |
|---|---|---|---|
| `premap_builder_node.py` | `premap_builder` | 1 | Integrates ZED clouds into a log-odds grid while you drive. Saves `raw_grid.npz` |
| `premap_process.py` | (not a node) | 1 to 2 | Command-line tool. Fits the walls and writes `prior_map.pgm`, `prior_map.yaml` and `premap_report.yaml` |
| `live_map_node.py` | `live_map` | 2 | Publishes `/map` from `/prior_map`, corrected by the camera |
| `viewpoint_node.py` | `viewpoints` | 2 | Publishes the candidate viewpoints on `exploration/viewpoints` |

| Launch file | Starts | Arguments (default) |
|---|---|---|
| `premap.launch.py` | The ZED wrapper, `premap_builder`, optionally RViz | `zed` (true), `camera` (zed2i), `mapping_config`, `output_dir` (`~/premap`), `preview_rate_hz` (1.0), `autostart` (false), `rviz` (false) |
| `prior_map.launch.py` | `nav2_map_server` on `/prior_map` plus its lifecycle manager | `map` (`~/premap/prior_map.yaml`), `frame_id` (map) |
| `live_map.launch.py` | `prior_map.launch.py`, `live_map` and (by default) `viewpoints` | `map`, `output_dir` (`~/live_map`), `update` (true), `viewpoints` (true) |

## ROS interfaces

Names without a leading slash are relative to the robot namespace. Frame, topic and rate defaults come from the `ros` section of `config/mapping.yaml`.

### Publishes

| Topic | Type | QoS | Node | Phase | Notes |
|---|---|---|---|---|---|
| `/map` | `nav_msgs/OccupancyGrid` | reliable, transient local, depth 1 | `live_map` | 2 | In `ros.map_frame`. 100 occupied, 0 free, -1 unknown. Published as soon as `/prior_map` arrives, then again when the obstacles change (checked every `live_map.publish_period_s`). Read by Navigation and by `viewpoints` (when planning from the map) |
| `exploration/viewpoints` | `geometry_msgs/PoseArray` | reliable, transient local, depth 1 | `viewpoints` | 2 | In `ros.map_frame`. Full snapshot of stopping poses for `base_link`, heading as a yaw quaternion. An empty array clears the set. Read by the Mission Controller |
| `/prior_map` | `nav_msgs/OccupancyGrid` | transient local (map server default) | `nav2_map_server` (started by `prior_map.launch.py`) | 2 | The map written by `premap_process.py`, in the court frame |
| `mapping/premap_grid` | `nav_msgs/OccupancyGrid` | reliable, transient local, depth 1 | `premap_builder` | 1 | Live preview in `ros.premap_frame` for RViz or the dashboard, at most `preview_rate_hz` times a second and only when new frames came in. Off with `preview_rate_hz:=0.0`. Kept off `/map` so it never clashes with Phase 2 |
| `/tf_static` | `tf2_msgs/TFMessage` | static broadcaster | `premap_builder` | 1 | `ros.odom_frame` to `ros.premap_frame`: the heading correction. Sent at start (identity) and again whenever the correction changes |

### Subscribes

| Topic | Type | QoS | Node | Phase | Notes |
|---|---|---|---|---|---|
| `ros.cloud_topic` (default `/zed/zed_node/point_cloud/cloud_registered`) | `sensor_msgs/PointCloud2` | sensor data (best effort) | `premap_builder` | 1 | ZED 2i point cloud, float32 x, y, z |
| `ros.cloud_topic` | `sensor_msgs/PointCloud2` | sensor data (best effort) | `live_map` | 2 | Only when `update:=true`. Each cloud is put in `ros.map_frame` with TF |
| `/prior_map` | `nav_msgs/OccupancyGrid` | reliable, transient local, depth 1 | `live_map` | 2 | A new message restarts the live map from it |
| `/map` | `nav_msgs/OccupancyGrid` | reliable, transient local, depth 1 | `viewpoints` | 2 | Only when planning from the map (`viewpoints_file:=''`). The default fixed list does not subscribe |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | tf2 defaults | `premap_builder`, `live_map` | 1, 2 | `premap_builder` needs `ros.odom_frame` to the cloud's frame (from the ZED). `live_map` needs `ros.map_frame` to the cloud's frame (Localisation's `map` to `odom` to camera chain). Clouds wait up to `ros.tf_max_age_s` for their TF, then are dropped and counted |

Each node reads TF through a small helper node spun in its own thread (`premap_builder_tf`, `live_map_tf`), so the TF buffer stays current while a cloud is being processed.

### Services provided

All are `std_srvs/srv/Trigger`.

| Service | Node | Phase | Does |
|---|---|---|---|
| `mapping/premap_start` | `premap_builder` | 1 | Starts recording a fresh grid, with odom as it is now. Refused while recording, or when no cloud arrived in the last second. Called by the Mission Controller |
| `mapping/premap_stop` | `premap_builder` | 1 | Stops recording and writes `<output_dir>/raw_grid.npz`; the reply message names the file. Refused while not recording; a failed save keeps recording. Called by the Mission Controller |
| `mapping/save_premap` | `premap_builder` | 1 | Writes `raw_grid.npz` without stopping |
| `mapping/save_live_map` | `live_map` | 2 | Writes `live_map.pgm`, `live_map.yaml` and `live_map_report.yaml` into `output_dir` |

`premap_builder` also saves on Ctrl+C when it is recording and has at least one frame (it never overwrites a file with an empty grid), and `live_map` saves on Ctrl+C. The premap service contract is still marked "proposed" in `first_responder_interfaces/README.md`.

### ROS parameters

| Node | Parameter | Default | Meaning |
|---|---|---|---|
| `premap_builder` | `mapping_config` | installed `mapping.yaml` | Config file |
| | `output_dir` | `~/premap` | Folder for `raw_grid.npz` |
| | `preview_rate_hz` | 1.0 | Preview rate; 0.0 turns it off. Give a decimal, Humble rejects an integer |
| | `autostart` | false | Record from launch, without `premap_start` |
| `live_map` | `mapping_config`, `arena_config` | installed files | Config files |
| | `output_dir` | `~/live_map` | Folder for saved live maps |
| | `update` | true | Correct the map from the camera; false relays `/prior_map` to `/map` unchanged |
| `viewpoints` | `viewpoints_file` | installed `viewpoints.yaml` | Fixed list; an empty string plans from `/map` instead |
| | `mapping_config`, `arena_config` | installed files | Config files |

### Files exchanged

| File | Written by | Read by |
|---|---|---|
| `raw_grid.npz` | `premap_builder` | `premap_process.py` |
| `prior_map.pgm`, `prior_map.yaml`, `premap_report.yaml` | `premap_process.py` | `nav2_map_server` (`prior_map.launch.py`) |
| `live_map.pgm`, `live_map.yaml`, `live_map_report.yaml` | `live_map` | Anyone (for inspection or a later run) |
| `config/viewpoints.yaml` | Made offline with `viewpoints.py` | `viewpoints` |

Not implemented: `mapping/reset_coverage`, `landmarks.yaml`, and any use of the YOLO sheet detections. The package has no sheet or standee subscriber.

## Quick start

Phase 1, with the car on the start mark and the ZED connected:

```bash
ros2 launch mapping_package premap.launch.py output_dir:=~/premap/run1 rviz:=true
ros2 service call /mapping/premap_start std_srvs/srv/Trigger   # then drive ONE smooth lap
ros2 service call /mapping/premap_stop  std_srvs/srv/Trigger   # saves raw_grid.npz
ros2 run mapping_package premap_process.py ~/premap/run1/raw_grid.npz
```

Phase 2, with Localisation running:

```bash
ros2 launch mapping_package live_map.launch.py map:=~/premap/run1/prior_map.yaml
```

This publishes `/prior_map`, `/map` and `exploration/viewpoints`.

## Files

| File | Purpose |
|---|---|
| `package.xml`, `CMakeLists.txt` | Package definition, dependencies, install and test rules |
| `scripts/premap_builder_node.py` | Phase 1 node (see [Recording a premap](#recording-a-premap)) |
| `scripts/premap_process.py` | Phase 1 command-line tool (see [Processing the premap](#processing-the-premap)) |
| `scripts/live_map_node.py` | Phase 2 node: `/prior_map` to a camera-corrected `/map` |
| `scripts/viewpoint_node.py` | Phase 2 node: `exploration/viewpoints` |
| `launch/premap.launch.py`, `prior_map.launch.py`, `live_map.launch.py` | Launch files (see the table above) |
| `config/arena.yaml` | Court size, zone sheets, start zone, glass wall. Edit per competition day |
| `config/mapping.yaml` | Robot, grid, cloud, heading, walls, landmarks, live map, visibility, candidate and ROS settings |
| `config/viewpoints.yaml` | The fixed viewpoint list the run publishes |
| `config/arena_map.json` | Arena map data used for generating the fixed viewpoint list |
| `config/premap.rviz` | RViz layout for the premap drive |
| `mapping_package/errors.py` | Shared error types with a fixed message, context and hint layout |
| `mapping_package/geometry.py` | Angles, quaternions, 2D poses and rigid transforms |
| `mapping_package/config.py` | Loads and validates the two YAML files into frozen dataclasses |
| `mapping_package/grid.py` | Log-odds occupancy grid: scan integration, free-space carving, masks |
| `mapping_package/io_utils.py` | Atomic writes, hashes, YAML data files, `raw_grid.npz` save and load |
| `mapping_package/cloud.py` | Filters one camera frame into obstacle points |
| `mapping_package/cloud_msg.py` | Reads x, y, z out of `PointCloud2` bytes, without `sensor_msgs_py` (not on Foxy) |
| `mapping_package/heading.py` | Per-frame heading correction so wall points line up with the court axes (`HeadingCorrector`) |
| `mapping_package/premap.py` | `PremapRecorder`: levels each frame with TF, keeps obstacle points, fills the grid; `occupancy_values` gives `OccupancyGrid` cells |
| `mapping_package/premap_session.py` | Start and stop rules of the `mapping/premap_*` services |
| `mapping_package/walls.py` | Fits the court walls in the premap grid and fixes the map frame |
| `mapping_package/prior_map.py` | Resamples the premap grid into the court frame and writes the nav2 map and fit report |
| `mapping_package/live_map.py` | `LiveMap`: corrects the prior map's obstacle boxes from camera evidence |
| `mapping_package/viewpoints.py` | Obstacle and wall faces, candidate poses, visibility, greedy cover, fixed list loading |
| `mapping_package/twin.py` | Digital twin of the court (simulated ZED and drifting odometry) for offline tests |
| `test/` | One test file per module, plus `test_viewpoint_node.py` and `test_premap_node_services.py`, which run the real nodes and are skipped without rclpy. `conftest.py` imports from source, so no build is needed |
| `HANDOFF.md` | Session notes: real-run results, known breakage and next steps. Read it for current state |

## How the files fit together

```mermaid
flowchart TD
    zed["ZED 2i<br/>PointCloud2 + TF"]
    builder["premap_builder_node.py<br/>Phase 1: drive and record"]
    rec["premap.py + cloud.py + heading.py<br/>PremapRecorder"]
    raw[("raw_grid.npz")]
    process["premap_process.py<br/>walls.py + prior_map.py"]
    prior[("prior_map.pgm / .yaml<br/>premap_report.yaml")]
    server["nav2_map_server<br/>/prior_map"]
    live["live_map_node.py<br/>live_map.py"]
    map["/map"]
    vp["viewpoint_node.py<br/>viewpoints.py"]
    vpfile[("config/viewpoints.yaml")]
    topic["exploration/viewpoints"]
    loc["Localisation<br/>TF map to camera"]

    zed --> builder
    builder --> rec
    rec --> raw
    raw --> process
    process --> prior
    prior --> server
    server --> live
    zed --> live
    loc --> live
    live --> map
    vpfile --> vp
    map -. "only if viewpoints_file is empty" .-> vp
    vp --> topic
```

Only the `scripts/*_node.py` files import `rclpy`. Everything in `mapping_package/` is plain Python and numpy (`live_map.py` also uses scipy), so it is tested without ROS running.

## Recording a premap

Start with the car **on the start mark**: the ZED odom origin is set at launch and the grid (`grid.half_size_m`, 14 m) is centred on it. Moving the car far after launch puts the arena outside the grid.

```bash
ros2 launch mapping_package premap.launch.py output_dir:=~/premap/run1 rviz:=true
```

The ZED wrapper starts with it (`zed:=false` if it already runs). Recording starts on `mapping/premap_start`, which the Mission Controller's dashboard calls (this also enables the gamepad), and ends with a save on `mapping/premap_stop`. Without the controller, call the services by hand or pass `autostart:=true`. Drive **one** smooth lap: drift grows with distance, so a second lap adds more error than coverage.

Optionally record a bag at the same time: `ros2 bag record -o ~/premap/run1/bag /zed/zed_node/point_cloud/cloud_registered /tf /tf_static` (about 10 MB/s).

Check the file:

```bash
python3 -c "from mapping_package.io_utils import load_raw_grid; g = load_raw_grid('$HOME/premap/run1/raw_grid.npz'); print(g.frame_id, g.log_odds.shape)"
```

### Per-frame behaviour

| Behaviour | Detail |
|---|---|
| Grid frame | `ros.premap_frame`: odom with the heading correction, centred on the odom origin. `premap_builder` publishes `odom` to `premap` on `/tf_static` |
| TF | `ros.odom_frame` from the cloud's frame, at the cloud's time stamp. A cloud waits up to `ros.tf_max_age_s` for its TF (retried every 50 ms, at most 3 waiting), then is dropped and counted |
| Heading correction | `heading.py` turns each frame so its wall points line up with the court axes. Off by default (`heading.search_yaw_deg: 0`, `relock_frames: 0`) |
| Grid range | Only points within `cloud.grid_max_range_m` are marked in the grid; the heading correction uses points up to `cloud.max_range_m` |
| One ray per hit cell | Obstacle points are grouped by grid cell and free space is carved once per cell, to the cell centre |
| Floor | Floor points do not clear cells; free space comes only from rays that end on an obstacle. Open floor with nothing behind it stays unknown |
| Status line | Every `ros.status_period_s`: frames, occupied cells, clouds skipped for missing TF or a malformed message, clouds waiting |

### Watching the grid in RViz

The node publishes the grid on `mapping/premap_grid` once a second while frames come in: black is occupied, white free, grey unknown.

- `rviz:=true` opens RViz with `config/premap.rviz`: fixed frame `odom`, top-down view, the grid, TF, and the ZED cloud (unticked, as it is heavy over Wi-Fi). rviz2 is not a package dependency.
- To view from a laptop, run RViz there with the same `ROS_DOMAIN_ID`: `rviz2 -d $(ros2 pkg prefix mapping_package)/share/mapping_package/config/premap.rviz`, or add a Map display by hand: topic `/mapping/premap_grid`, Durability Policy Transient Local.
- Each preview is about 310 KB with the shipped grid (560 x 560 cells). On a weak link, lower the rate with `preview_rate_hz:=0.5`.

What to look for while driving: walls that stay thin and straight (thick or doubled walls mean odom drift or a wrong `robot.camera_height_m`), occupied cells where nothing stands (ceiling or overhead points), and grey gaps behind obstacles still to be driven past.

## Processing the premap

```bash
ros2 run mapping_package premap_process.py ~/premap/run1/raw_grid.npz [--out DIR] [--config DIR]
```

Not a node. It loads `raw_grid.npz`, fits the court walls (`walls.py`), builds the prior map (`prior_map.py`) and writes next to the input (or to `--out`):

- `prior_map.pgm` and `prior_map.yaml`: trinary map for `nav2_map_server`, in the court frame;
- `premap_report.yaml`: court size and scale, wall inliers, warnings and map cell counts.

Exit code 0 on success, 1 on an error (the message says what to try).

**Court frame.** Origin at the court corner inside `corner_zones_ccw[0]` (red), +x along the wall to the second zone (yellow, the short wall), +y towards the fourth (green). Axes follow the walls in true metres, so the frame is the same whichever zone the drive started from. Never change `corner_zones_ccw` after a premap has been processed.

**Wall fit.**

- Sequential RANSAC gives the court axes, then walls are picked as the band pair whose spacing best matches the court size in `arena.yaml`. Clutter behind a wall and rows of boxes lose on spacing.
- The odom distance scale is the fitted size over the `arena.yaml` size. It warns past `walls.scale_warn` and fails past `walls.scale_error`.
- `glass_wall` in `arena.yaml` (for example `[red, yellow]`) names a wall that is never searched for, because the camera sees almost nothing on glass. It is placed from the opposite wall and the court size. A single other weak wall is inferred the same way, with a warning.
- The premap start may be up to `walls.start_margin_m` farther from its court corner than the zone diagonal.

**Prior map.**

- Outside the court, and on the walls (drawn 0.10 m thick), every cell is occupied, so the court is closed even where a wall is glass or was seen smeared.
- Within `landmarks.wall_exclusion_band_m` inside a wall, cells are free unless unobserved.
- Elsewhere inside, the premap grid decides: occupied, free or unknown. Unknown cells stay in the map (about 12% in the first arena run), so Navigation's planner must allow unknown space or route around it.

## Live map

`live_map.launch.py` starts `prior_map.launch.py` (map server on `/prior_map`) and `live_map`. `live_map` publishes `/map` as soon as the prior map arrives, so Navigation has a map before the car moves, and `viewpoints` unless `viewpoints:=false`.

Every occupied blob inside the court of the prior map becomes a *box*: the smallest rectangle around it. While the car drives, each camera cloud is put in `ros.map_frame` with the pose from Localisation and added to an evidence grid. Every `live_map.publish_period_s` the boxes are corrected:

- each box is searched for near where the prior map has it (`box_search_m`, `box_search_deg`) and its sides are fitted to the faces the camera saw; a side never seen stays as in the prior map;
- a box seen as free floor and found nowhere near is dropped (`missing_free_fraction`);
- solid blobs of evidence that no box explains, away from the walls, are added as rectangles (`new_min_area_m2`);
- the walls and everything outside the court never change.

The published map is redrawn from the rectangles, so smear in the evidence never reaches Navigation. The map is only as good as the pose from Localisation. `update:=false` relays the prior map to `/map` unchanged. Save at any time with `ros2 service call /mapping/save_live_map std_srvs/srv/Trigger`.

## Viewpoints

`viewpoint_node.py` (node name `viewpoints`) publishes the poses the Mission Controller drives to on `exploration/viewpoints` (`geometry_msgs/PoseArray`, reliable, transient local, depth 1) in `ros.map_frame`. Each pose is a stopping position of `base_link` with the camera heading as a yaw quaternion; every message is the full set.

**Fixed list (default).** The node reads [`config/viewpoints.yaml`](config/viewpoints.yaml) once at startup, publishes it once, and never changes it during the run, even when `live_map` updates `/map` (the node does not subscribe to `/map`). The list was made from the second arena map with `viewpoints.py`, keeping only poses the car can drive into and back out of from every start zone under Navigation's Foxy settings (forward only, turning radius 0.45 x 1.15 m, zones passable), with the camera 0.27 m ahead of `base_link` (`robot.camera_x_m`). It must also see the court walls (`candidates.wall_face_length_m`), is the fewest poses (exact set cover) and was checked leg by leg with Navigation's Smac model. It has 44 poses covering all 103 wall faces and all 93 obstacle faces. The last two (42 and 43) are in the narrow corridor beside the box at (5.25, 5.75) and are the only poses that see its 2 faces towards the right wall; they are kept although the planner often fails to reach them. Point `viewpoints_file` at another file to use a different list; a bad file stops the node with an error.

**Planned from `/map`** (`viewpoints_file:=''`). The node subscribes to `/map` and plans with `viewpoints.py` at most `ros.update_rate_hz` times a second, only when the obstacles changed (one appeared or went, or one moved or resized by more than `candidates.replan_shift_m`). A replan keeps every earlier pose that still sees a face. A map with no obstacles gives an empty array, which clears the set. The node publishes only when the poses change, and unchanged poses stay bit-identical, so the controller's list of visited viewpoints still matches. If planning fails (`CoverageError`), it logs the error and the last set stays.

Standalone: `ros2 run mapping_package viewpoint_node.py`.

How `viewpoints.py` plans, on the map as `live_map_node` publishes it (100 occupied, 0 free, -1 unknown):

| Step | Rule | Settings |
|---|---|---|
| Obstacles | Each 8-connected occupied blob inside the court (from `arena.yaml`; the walls lie outside it) becomes its smallest rectangle, as in `live_map.py`. Smaller blobs are noise | `landmarks.min_obstacle_area_m2`, `landmarks.wall_exclusion_band_m` |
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

## Configuration

Two files in `config/`. Both are read by `config.py`, which checks every value before anything runs.

| File | Holds | Edit when |
|---|---|---|
| `arena.yaml` | Court length and width, zone sheet size, `corner_zones_ccw`, `first_wall`, `premap_start_zone`, `glass_wall` | The court is measured, or the judges change the start zone |
| `mapping.yaml` | Everything else, grouped by section: `robot`, `grid`, `cloud`, `heading`, `walls`, `landmarks`, `live_map`, `visibility`, `candidates`, `ros` | A part is remeasured, a threshold needs tuning, or a frame or topic name changes |

Rules the loader enforces:

- Every key is required. There are no hidden defaults in the code, so the YAML is the single source of truth.
- Unknown keys are rejected, with a suggestion for typos (`resoluton_m` gives "did you mean 'resolution_m'?").
- Duplicate keys are rejected instead of the last one silently winning.
- Booleans, NaN and infinity are rejected for numbers. Whole numbers are accepted for decimal fields.
- Fields that depend on each other are checked together (for example `min_range_m` below `max_range_m`).
- All problems are reported in one error, each with its full key, so one edit-and-retry fixes everything.
- `check_compatible(arena, config)` checks the two files against each other (the grid must cover the court diagonal).

Comments in the YAML mark each value: `[CHECK]` means unverified, measure or confirm it; `[TUNE]` means a starting value to adjust from test data.

```python
from mapping_package.config import load_arena_config, load_mapping_config, check_compatible

arena = load_arena_config('config/arena.yaml')
config = load_mapping_config('config/mapping.yaml')
check_compatible(arena, config)
print(config.grid.resolution_m, arena.premap_start_zone)
```

## Library notes

### Errors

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
| `LandmarkError` | A landmark (obstacle or sheet) is missing or ambiguous |
| `CoverageError` | Too many faces (obstacle or wall) no viewpoint candidate can see (including no candidates at all) |

Writing code: `raise WallFitError('message', hint='what to try', step='walls', inliers=n)`. To add detail while an error travels up, use `raise exc.add_context(step='walls')`. For logs, `exc.short()` gives a single line and `exc.signature` identifies repeats.

### Geometry conventions

All code in the package follows these, so values can be passed between modules without conversion.

| Topic | Convention |
|---|---|
| Angles | Radians. `wrap_angle` returns values in [-pi, pi] |
| Quaternions | Order (x, y, z, w), as in ROS messages. An all-zero quaternion raises `ValueError` (ROS messages default to it, so it usually means an unset field) |
| `Rigid2D` | The transform `T_parent_child`. `T.apply(points)` takes points in the child frame and returns them in the parent frame. `points` has shape `(..., 2)` |
| `T.compose(U)` or `T @ U` | Applies `U` first, then `T` |
| Quarter turns | `Rigid2D.from_quarter_turns(k)` is exact (no rounding error) |
| Errors | `geometry` raises plain `ValueError`. The calling node adds the file, topic or step context |

### Occupancy grid

`LogOddsGrid` in `grid.py` is the map the premap builder fills while you drive. It is square, axis aligned and centred on a point you choose, in one fixed frame. Unobserved cells sit at probability 0.5.

| Item | Behaviour |
|---|---|
| Cell indexing | Arrays are `[iy, ix]`. Cell `(ix, iy)` covers `x0 + ix * res` up to the next cell edge, where `origin_xy` is the lower left corner. A point exactly on an edge belongs to the upper cell |
| One scan | Each cell gets at most one hit update and one miss update per scan, however many points land in it, so a dense cloud cannot saturate a cell in one frame |
| Hit and free in one scan | A cell that is hit is never also marked free in the same scan |
| Clamping | Log-odds stay between `p_min` and `p_max`, so a cell can always recover from noise |
| Bad points | Non-finite points, points beyond `max_range_m` and points outside the grid are ignored, never an error |
| Masks | `occupied_mask(p_occupied)` is at or above the threshold, `free_mask(p_free)` is at or below it, `unknown_mask(p_free, p_occupied)` is everything between, including unobserved cells |
| Restoring | `load_log_odds(array)` replaces the stored values. `model`, `half_size_m`, `center_xy` and `origin_xy` report how the grid was built |

`integrate_cloud(t_odom_sensor, points_xy, max_range_m=...)` takes sensor-frame points plus the sensor pose; `integrate_scan(sensor_xy, hits_xy, max_range_m=...)` takes points already in the grid frame; `integrate_hits_only(hits_xy)` marks hits without carving free space.

### Data files and raw grid

`io_utils.py` holds the file helpers. Every failure is a `DataFileError` that names the file and says what to try.

| Function | Does |
|---|---|
| `atomic_write_bytes(path, data)` | Writes through a temporary file and renames it, so a crash or power loss never leaves half a file. Creates parent folders |
| `array_sha256(array)`, `file_sha256(path)` | Fingerprints used to tie the output files of one premap run together |
| `load_yaml(path)`, `save_yaml(path, data)` | YAML data files and reports. `save_yaml` keeps key order and converts numpy values and tuples for you |
| `plain(value)` | The converter behind `save_yaml` |
| `save_raw_grid(path, grid, frame_id=...)`, `load_raw_grid(path)` | Write and read `raw_grid.npz`. `load_raw_grid` returns a `RawGrid`, and `.to_grid()` rebuilds a `LogOddsGrid` |

`raw_grid.npz` stores the log-odds array and the grid metadata only: frame name, resolution, half size, lower left corner, the four update probabilities, a format version and a hash of the array. It does **not** store a start pose. `load_raw_grid` refuses the file with a `DataFileError` when it is missing, truncated or not a valid archive (pickled objects are never loaded); keys are missing or extra; the format version differs from the code; the log-odds do not match the stored hash; or the metadata does not describe a valid grid.

### Point cloud filtering

`cloud.py` expects points in a camera-level frame: origin at the camera, z up, no tilt. `PremapRecorder` makes this frame by rotating each cloud with the full rotation of `T_odom_camera` from TF. Height above the floor is `z + camera_height_m`, so a wrong camera height shifts every height. The camera's odom z is not used, so slow vertical odom drift does not change which points are obstacles. Levelling assumes the ZED odom frame is gravity aligned (unverified).

| Step | Rule | Setting |
|---|---|---|
| 1 | Keep every Nth point | `cloud.stride` |
| 2 | Drop NaN and infinite points (the ZED marks invalid depth with NaN) | |
| 3 | Drop points nearer or farther than the range limits (straight-line distance from the camera, edges kept) | `min_range_m`, `max_range_m` |
| 4 | Obstacle point: height at or above the limit. No upper limit, because the map is 2D and anything above the floor blocks the car | `obstacle_z_min_m` |

Known risk of having no upper limit: a low ceiling, light or overhead fitting in view becomes a phantom obstacle. Check the first premap for occupied cells where nothing stands on the floor.

## Design rules

- Only the `scripts/*_node.py` files import `rclpy`. Everything in `mapping_package/` is plain Python and numpy (and scipy for `live_map.py`), so it can be tested without ROS running.
- The code must run on Python 3.8 (ROS 2 Foxy on the Jetson) as well as 3.10 (Humble on the laptop). Not available on 3.8, so not used: `dataclass(slots=True)` and `dataclass(kw_only=True)` (3.10), `functools.cache` (3.9), and `tuple[...]`, `list[...]`, `dict[...]` or `X | Y` anywhere Python evaluates them at run time (aliases, `get_type_hints`). Inside annotations they are fine, because every module starts with `from __future__ import annotations`. `pyrightconfig.json` is set to 3.8 so the editor flags these.
- Only ROS APIs present in both Foxy and Humble are used in the nodes.
- Imports follow ament's flake8 rules (`google` import order). ament does not know `mapping_package` is this package, so it counts it as third party: `from mapping_package...` lines sort alphabetically with `numpy`, `pytest` and `yaml` (so before them), names inside one import are sorted ignoring case, and `from x import y` sorts with `import x` by module name.

## Build and test

From the workspace root, inside the ROS 2 Humble environment (laptop). On the Jetson the same commands work with `foxy` in place of `humble`:

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths mapping_package --ignore-src -y
colcon build --packages-select mapping_package --symlink-install
source install/setup.bash
colcon test --packages-select mapping_package && colcon test-result --verbose
```

`colcon test-result` counts one extra failure for the `unit_tests` wrapper when any test fails; the real failures are listed above it.

Without ROS, from the package folder (needs `numpy`, `scipy`, `pyyaml`, `pytest`; add `uv` for the 3.8 check):

```bash
python3 -m pytest test -q
uv run --python 3.8 --with "numpy==1.17.4" --with "pyyaml==5.3.1" --with "pytest<8" \
    python -m pytest test -q -p no:cacheprovider       # Foxy's Python and Ubuntu 20.04 library versions
```

Tests that start real nodes (`test_viewpoint_node.py`, `test_premap_node_services.py`) are skipped without rclpy. `HANDOFF.md` lists tests known to be out of date.

## Troubleshooting

Rows are added as problems are found. Add the exact message you saw.

| Symptom | Cause | Fix |
|---|---|---|
| Editor reports "unknown symbol" on `from mapping_package import errors` | The outer and inner folders are both named `mapping_package`, so the editor sees a namespace package | Keep `pyrightconfig.json` in the outer package folder (`pythonVersion` 3.8, `include` list) |
| A `ConfigError` header shows `...` and no file name | Not expected: paths are clipped at the start so the file name stays | Check `_MAX_PATH_CHARS` (120) and `_MAX_VALUE_CHARS` (80) in `errors.py` |
| `ConfigError: ... : unknown key` for `glass_wall` or `start_margin_m` missing, or for old keys such as `sheets`, `cloud.obstacle_z_max_m`, `sheet_hsv` | Your YAML is older or newer than the code | Compare with the shipped `config/*.yaml`: add the missing keys, delete the removed ones |
| `DataFileError: ... do not match their stored hash` | `raw_grid.npz` was edited, or the copy was cut short | Re-run `premap_builder`, or copy the file again |
| Occupied cells in the premap where nothing stands on the floor | Ceiling or overhead points: there is no upper height limit | Lower `cloud.max_range_m`, or check the camera tilt and `robot.camera_height_m` |
| Premap has 0 occupied cells | The car moved far from the start mark after launch, so the arena is outside the grid | Relaunch with the car on the start mark |
| `colcon test` fails in `flake8` or `pep257` but `pytest` passes | ament has stricter rules (docstring layout D213, two blank lines, import order) | Run `colcon test-result --verbose` and fix the lines it lists. For `I100`/`I101`, see the import rule under Design rules |
| On the Jetson: `TypeError: dataclass() got an unexpected keyword argument 'slots'`, `'type' object is not subscriptable`, or `module 'functools' has no attribute 'cache'` | A 3.9+ feature reached a file Foxy's Python 3.8 runs | Replace it as listed under Design rules, then run the 3.8 test command above |
| `colcon build` fails on a fresh clone: `install DIRECTORY given unknown argument` or a missing `launch` folder | A folder listed in `install(DIRECTORY ...)` is empty, and git does not keep empty folders | List a folder in `CMakeLists.txt` only once it holds a file |
| `premap_builder` status line: `frames 0` and `skipped: no TF` rising | TF from `ros.odom_frame` to the cloud's frame is missing or late | Check `ros2 run tf2_ros tf2_echo odom zed_left_camera_frame`; check `ros.odom_frame`; raise `ros.tf_max_age_s` if TF lags |
| `premap_builder` status line: `frames 0`, nothing skipped | Not recording yet, or no clouds arrive | Call `mapping/premap_start` (or use `autostart:=true`); check `ros2 topic hz` on `ros.cloud_topic` (the subscription uses best-effort QoS) |
| `mapping/premap_start` refused: no point cloud | No cloud arrived in the last second | Check the ZED wrapper and `ros.cloud_topic` |
| `bad cloud skipped: the cloud has no 'z' field` or `must be one float32` | The cloud topic is not an x, y, z float32 cloud | Point `ros.cloud_topic` at the ZED registered cloud |
| `no frames recorded, nothing saved` on Ctrl+C | Nothing was integrated, so the old `raw_grid.npz` was kept | Fix TF or the topic as above, then record again |
| `premap_process.py`: `WallFitError` (walls doubled, size or scale out of range) | Odom drift: a second lap, or a long drive, smeared the walls | Record one lap only; see `HANDOFF.md` for the real-run findings. Try `walls.start_margin_m` or the tolerances in `mapping.yaml` |
| `rosdep` cannot resolve `tf2_ros_py` on Foxy | Package name differs on Foxy (unverified) | Check `apt-cache policy ros-foxy-tf2-ros-py`; if missing, `tf2_ros` provides the Python module there |
| RViz Map display stays empty, `No map received` | QoS mismatch, wrong fixed frame, or no frames integrated yet | Set the display's Durability Policy to Transient Local and Fixed Frame to `odom`; check the status line shows `frames` rising |
| RViz shows the grid but it jumps or smears while turning | Odom drift, or the cloud's TF stamp does not match its data | Drive slower, especially when turning; check `tf2_echo odom zed_left_camera_frame` is smooth |
| `premap_builder` fails to start: `InvalidParameterTypeException` on `preview_rate_hz` | The rate was given as an integer (`preview_rate_hz:=1`) | Give a decimal: `preview_rate_hz:=1.0` |
| `live_map` never publishes `/map` | `/prior_map` has not arrived: map server not active or wrong `map` path | Start `prior_map.launch.py` (or `live_map.launch.py`); check `ros2 topic echo /prior_map --once` and the lifecycle manager log |
| `/map` does not change although the car drives | `update:=false`, or clouds dropped for missing TF `ros.map_frame` to the camera | Check `update`, and that Localisation publishes `map` to the camera frame; read the `live_map` status line |
| `viewpoints: waiting for /map (is live_map running?)` repeating | Planning from `/map` (`viewpoints_file:=''`) but no map arrives | Start `live_map`, or use the fixed list |
| `viewpoints not updated: CoverageError: N of M obstacle faces cannot be seen from any candidate viewpoint` | Obstacles too close together or to a wall for the car to stand where it sees them, or the map has phantom blobs | Check the map for phantom obstacles; check `robot.radius_m` and `clearance_margin_m`; raise `candidates.max_blind_fraction` to accept the blind faces |
