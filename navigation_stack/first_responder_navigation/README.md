# first_responder_navigation (ROS 2 Humble)

The navigation package that runs on the car. It configures Nav2 for a forward-only car that can't turn on the spot, and adds three small nodes:

| Node | What it does |
| --- | --- |
| `cost_service` | Serves `navigation/estimate_travel_time` ([EstimateTravelTime](../../first_responder_interfaces/srv/EstimateTravelTime.srv)). See [How travel time is estimated](#how-travel-time-is-estimated). It never touches the active goal. |
| `keepout_mask` | Publishes the mask for Nav2's keep-out filter. It works out the start zone from the first pose inside exactly one zone, the same rule as the Mission Controller. Every other zone is keep-out until a valid `perception/exit_clue` for this run arrives, then only that zone is lifted. |
| `localisation_watchdog` | The last gate before the car. It sends zero velocity in four cases: the pose is uncertain or stale; the camera point cloud is stale (Humble's Collision Monitor ignores stale data rather than stopping); commands stop arriving mid-drive (the car driver holds the last command). Nav2 then fails the goal. |

Velocity chain:

```
controller / behaviours -> cmd_vel_nav -> velocity_smoother -> cmd_vel_smoothed
  -> collision_monitor -> cmd_vel_safe -> localisation_watchdog -> car (topics.cmd_vel_out)
```

## Config

| File | Holds |
| --- | --- |
| [config/arena_zones.yaml](config/arena_zones.yaml) | **Shared with the Mission Controller.** `<colour>_zone_bounds` and `<colour>_exit_pose` in `map`, using the same keys as `mission_control`. The `/**` wildcard means any node can load it. The shipped file is an **example**; regenerate it on the day (below). |
| [config/robot.yaml](config/robot.yaml) | The one place for measured or not-yet-agreed values: footprint, turning radius, speeds, frames and topics. Everything marked **TBD** is a placeholder. |
| [config/nav2_params.yaml](config/nav2_params.yaml) | Nav2 tuning. The planner values come from [../hybrid_astar](../hybrid_astar/). `"${...}"` values are filled from robot.yaml at launch. |
| [behavior_trees/navigate_no_spin.xml](behavior_trees/navigate_no_spin.xml) | Replans at 1 Hz. On failure it clears the costmaps, waits, backs up slowly and briefly, retries once, then fails. It never spins. |

### Zone file for the day

The map frame follows Mapping's `arena.yaml`: origin at the start-zone centre, x axis towards the `heading_towards` zone. After the start-zone draw:

```bash
ros2 run first_responder_navigation make_arena_zones --start red --ahead yellow --right green \
    --width 7.0 --length 10.0 --ahead-wall long -o ~/arena_zones.yaml
```

- `--ahead`: Mapping's `heading_towards`.
- `--left` or `--right`: the zone next to the start on the other wall.
- `--ahead-wall`: whether `--ahead` lies along the long or the short wall.
- Court size: use the same measured numbers as Mapping.

Pass the same file to navigation (`arena_zones:=`) and to the Mission Controller (`--params-file`).

### Rule checks at launch

At launch, [params.py](first_responder_navigation/params.py) builds the final parameter file and **refuses to start** if a CLAUDE.md rule is broken:

- The padded half-width is ≥ 0.4 m.
- The planner is not `DUBIN`.
- Unknown space is treated as free.
- RPP is allowed to reverse or rotate on the spot.
- There is any spin behaviour, or the behaviour tree backs up faster than `backup_speed`.
- The inflation scaling factors don't match.
- The zone file is missing or invalid.
- **The whole car could end outside an exit zone.** For each `<colour>_exit_pose`, it checks every heading the Mission Controller may pick (the quadrant facing the corner) and every stop the goal checker accepts (within `xy_goal_tolerance` and `yaw_goal_tolerance`). The car must stay at least `arena.exit_margin` inside the zone.

It warns, but still starts, if the stop polygon is shorter than the braking distance (from latency and `max_decel`) or if the inflation gives no gradient.

## How travel time is estimated

1. **Speed per cell:** from the global costmap, which includes inflation and keep-out. A cell gets the speed Regulated Pure Pursuit would drive there: full speed in the open, slower near obstacles, and impassable where the padded car doesn't fit.
2. **Dijkstra, not A\*:** one search gives the time to *every* cell. The Mission Controller asks for many goals per round within a **1 s** timeout, so one search answers them all. Edge times are the same in both directions, so a search from the exit also answers "viewpoint → exit" for every viewpoint. Searches are cached until the costmap changes. A full-arena search takes about 0.04 s on a laptop.
3. **Heading:** the grid ignores heading, so it also takes the Dubins length ÷ max speed and returns the larger.
4. **Approach check:** a forward-only car must arrive along a curve no tighter than its turning radius. If every arc it could arrive on hits an obstacle within one turning radius behind the goal, the answer is `UNREACHABLE`. A typical case is a goal close to a wall, facing away from it. Without this check the grid time looks fine, Ryan's controller picks the goal, and Nav2 then fails on it. Tested on 335 simulated viewpoints: no reachable goal was rejected. The real route comes from Nav2's Smac Hybrid-A\*. It is too slow to call for every candidate (50–500 ms each), which CLAUDE.md §6 rules out.

## Build and run (Ubuntu 22.04 / WSL2, Humble)

```bash
sudo apt install ros-humble-navigation2
source /opt/ros/humble/setup.bash
cd <repo root>
colcon build --packages-up-to first_responder_navigation
source install/setup.bash

ros2 launch first_responder_navigation navigation.launch.py arena_zones:=$HOME/arena_zones.yaml
# options: namespace:=robot  start_zone:=red (else inferred)  robot_config:=/path/robot.yaml
ros2 param set /keepout_mask exit_zone green      # lift a zone by hand when testing
```

Nav2 also needs these from other packages: `/map` (Mapping), the `map → odom → base_link` TF (Localisation), and the ZED point cloud. To run without them, use [../navigation_sim](../navigation_sim/).

## Tests

The rule checks, zones, travel-time estimates and watchdog logic are pure Python, so they run anywhere, including Windows without ROS:

```bash
python -m unittest discover -s test -v       # or: colcon test --packages-select first_responder_navigation
```

The nodes and launch file have **not been run under ROS yet**; they were checked only for Python syntax. The first run on Humble is the real test.

## Still to agree (flagged, not invented)

| Item | Placeholder | With |
| --- | --- | --- |
| Footprint, turning radius, speeds, accel/decel | robot.yaml `vehicle`, `speeds` | Measure, then fit with [../math_model](../math_model/) |
| How commands reach the car | `topics.cmd_vel_out: cmd_vel`, `geometry_msgs/Twist`. Ryan's notes say the reference driver reads `cmd_vel` and holds the last command. Steering and throttle conversion is not built. | Car driver |
| ZED point cloud and odometry topics | `/zed/zed_node/point_cloud/cloud_registered` (Mapping uses the same), `odom` | ZED launch |
| Zone file | Generated by `make_arena_zones`. The Mission Controller must load the same file. | Ryan |
| Corner zone size | 1.5 m (scoring sheet §4.4). Mapping's `arena.yaml` has `sheet_size_m: 1.0` ("rules say about 1 m"), from the older brief. | Kiran |
| Viewpoints the car can't reach | In simulated arenas, about 1 in 3 viewpoints 1 m from an obstacle were hard or impossible for a forward-only car with a 0.9 m turning radius, mostly close to a wall and facing away from it. The Cost Service reports the clear cases as `UNREACHABLE`. It would be better if Mapping's viewpoint chooser kept only poses with clear space behind them (one turning radius of arc). | Kiran |
| `/map` QoS | `map_subscribe_transient_local: true`, matching Mapping's README (transient local) | Kiran |
| Watchdog thresholds | `max_xy_std 0.15 m`, `max_yaw_std 0.20 rad` | Maryse |
| Exit signal for keep-out | Uses `perception/exit_clue` directly, with the same rule as the Mission Controller (first clue for this run that isn't the start zone). An explicit "exit chosen" signal would be cleaner, but it would be a contract change. | Ryan |
| Package maintainer email | `todo@example.com` in package.xml and setup.py | You |

`first_responder_navigation/dubins.py` is a copy of `../hybrid_astar/dubins.py`, because a ROS package must be self-contained. A test fails if the two drift apart.
