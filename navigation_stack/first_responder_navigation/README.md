# first_responder_navigation (ROS 2 Humble)

The navigation package that runs on the car. It configures Nav2 for a forward-only car that can't turn on the spot, and adds three small nodes:

| Node | What it does |
| --- | --- |
| `cost_service` | Serves `navigation/estimate_travel_time` ([EstimateTravelTime](../../first_responder_interfaces/srv/EstimateTravelTime.srv)). It runs Dijkstra over the global costmap, using the speeds Regulated Pure Pursuit would drive near obstacles, then takes the larger of that time and the Dubins length ÷ max speed. It never touches the active goal. |
| `keepout_mask` | Publishes the mask for Nav2's keep-out filter. Every non-start zone is keep-out until a valid `perception/exit_clue` for this run arrives, then only that zone is lifted. Zone positions come from launch parameters. |
| `localisation_watchdog` | The last gate before the car. It sends zero velocity when the `localization/pose` covariance is too large or the pose is stale, so Nav2 then fails the goal. |

Velocity chain:

```
controller / behaviours -> cmd_vel_nav -> velocity_smoother -> cmd_vel_smoothed
  -> collision_monitor -> cmd_vel_safe -> localisation_watchdog -> car (topics.cmd_vel_out)
```

## Config

| File | Holds |
| --- | --- |
| [config/robot.yaml](config/robot.yaml) | The one place for measured or not-yet-agreed values: footprint, turning radius, speeds, frames, topics and arena geometry. Everything marked **TBD** is a placeholder. |
| [config/nav2_params.yaml](config/nav2_params.yaml) | Nav2 tuning. The planner values come from [../hybrid_astar](../hybrid_astar/). `"${...}"` values are filled from robot.yaml at launch. |
| [behavior_trees/navigate_no_spin.xml](behavior_trees/navigate_no_spin.xml) | Replans at 1 Hz. On failure it clears the costmaps, waits, backs up slowly and briefly, retries once, then fails. It never spins. |

At launch, [params.py](first_responder_navigation/params.py) builds the final parameter file and **refuses to start** if a CLAUDE.md rule is broken:

- The padded half-width is ≥ 0.4 m.
- The planner is not `DUBIN`.
- Unknown space is treated as free.
- RPP is allowed to reverse or rotate on the spot.
- There is any spin behaviour, or the behaviour tree backs up faster than `backup_speed`.
- The exit tolerance can't keep the whole car inside the zone.
- The inflation scaling factors don't match.
- The start zone or the corner colours are invalid.

It warns, but still starts, if the stop polygon is shorter than the braking distance (from latency and `max_decel`) or if the inflation gives no gradient.

## Build and run (Ubuntu 22.04 / WSL2, Humble)

```bash
sudo apt install ros-humble-navigation2
source /opt/ros/humble/setup.bash
cd <repo root>
colcon build --packages-select first_responder_interfaces first_responder_navigation
source install/setup.bash

ros2 launch first_responder_navigation navigation.launch.py start_zone:=red
# options: namespace:=robot  arena_origin:="x,y,yaw"  robot_config:=/path/robot.yaml
ros2 param set /keepout_mask exit_zone green      # lift a zone by hand when testing
```

Nav2 also needs these from other packages: `/map` (Mapping), the `map → odom → base_link` TF (Localisation), and the ZED point cloud.

## Tests

The rule checks, keep-out zones and travel-time estimates are pure Python, so they run anywhere, including Windows without ROS:

```bash
python -m unittest discover -s test -v       # or: colcon test --packages-select first_responder_navigation
```

The nodes and launch file have **not been run yet**, because there was no ROS machine. They were checked only for Python syntax. The first run on Humble is the real test.

## Still to agree (flagged, not invented)

| Item | Placeholder | With |
| --- | --- | --- |
| Footprint, turning radius, speeds, accel/decel | robot.yaml `vehicle`, `speeds` | Measure, then fit with [../math_model](../math_model/) |
| How commands reach the car | `topics.cmd_vel_out: cmd_vel`, `geometry_msgs/Twist` assumed. Steering and throttle conversion is not built. | Car driver |
| ZED point cloud and odometry topics | `/zed/zed_node/point_cloud/cloud_registered`, `odom` | ZED launch |
| Arena origin and corner colours in `map` | robot.yaml `arena`, or the `arena_origin` launch argument | Localisation (map frame) and the day's layout |
| `/map` QoS | `map_subscribe_transient_local: true` | Kiran |
| Watchdog thresholds | `max_xy_std 0.15 m`, `max_yaw_std 0.20 rad` | Maryse |
| Exit signal for keep-out | Uses `perception/exit_clue` directly. An explicit "exit chosen" signal from the Mission Controller would be cleaner, but it would be a contract change. | Ryan |
| Package maintainer email | `todo@example.com` in package.xml and setup.py | You |

`first_responder_navigation/dubins.py` is a copy of `../hybrid_astar/dubins.py`, because a ROS package must be self-contained. A test fails if the two drift apart.
