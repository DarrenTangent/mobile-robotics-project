# first_responder_navigation (ROS 2 Humble and Foxy)

The navigation package that runs on the car. It configures Nav2 for a car that can't turn on the spot. On Foxy, planned routes may include short reverse sections when that is clearly shorter. The car has no rear camera, so reversing is slow, short and only into space that has been seen (see [Reversing](#reversing)). It adds these nodes:

| Node | What it does |
| --- | --- |
| `cost_service` | Serves `navigation/estimate_travel_time` ([EstimateTravelTime](../../first_responder_interfaces/srv/EstimateTravelTime.srv)). See [How travel time is estimated](#how-travel-time-is-estimated). It never touches the active goal. |
| `keepout_mask` | Publishes the mask for Nav2's keep-out filter. It works out the start zone from the first pose inside exactly one zone, the same rule as the Mission Controller. Every other zone is keep-out until a valid `perception/exit_clue` for this run arrives, then only that zone is lifted. |
| `path_follower` | Foxy, `reversing.planned`: drives routes with forward **and** reverse sections, in place of controller_server's RPP, which can't reverse. See [Reversing](#reversing). |
| `localisation_watchdog` | The last gate before the car. It sends zero velocity when the pose is uncertain or stale, when the camera point cloud is stale (Humble's Collision Monitor ignores stale data rather than stopping), or when commands stop arriving mid-drive (the car driver holds the last command). On Foxy it also smooths commands and runs the stop box ([below](#foxy-the-cars-jetson-nav2-047)). Nav2 then fails the goal. |

Velocity chain:

```
controller / behaviours -> cmd_vel_nav -> velocity_smoother -> cmd_vel_smoothed
  -> collision_monitor -> cmd_vel_safe -> localisation_watchdog -> car (topics.cmd_vel_out)
```

## Foxy (the car's Jetson, Nav2 0.4.7)

The car's Jetson runs Foxy. `distro:=foxy` (the default when `ROS_DISTRO` is `foxy`) launches the Foxy servers with [config/nav2_params_foxy.yaml](config/nav2_params_foxy.yaml), which replaces the Nav2 server sections; our own nodes keep their settings in `nav2_params.yaml`. Every key in the Foxy file was checked against the Foxy 0.4.7 source.

| Humble | Foxy |
| --- | --- |
| `nav2_smac_planner/SmacPlannerHybrid` | `smac_planner/SmacPlanner` (already installed: `ros-foxy-smac-planner`); time limit in ms |
| `behavior_server` | `recoveries_server` with `back_up` and `wait`, still no spin |
| BackUp `backup_dist: 0.4` | **`-0.4`**: in Foxy a positive distance drives *forwards*. [navigate_no_spin_foxy.xml](behavior_trees/navigate_no_spin_foxy.xml); the launch check rejects the wrong sign for either version. |
| Keep-out costmap filter | Foxy has no costmap filters. A second static layer (`keepout_layer`) reads `keepout_mask`, combined with `use_maximum`. A static layer resizes the costmap to whatever grid it gets, so on Foxy `keepout_mask` draws on the `/map` grid. Cells outside the zones are unknown (-1), so the mask never turns unknown map into free space. |
| `velocity_smoother` + `collision_monitor` | `localisation_watchdog` does both (below) |

On Foxy the watchdog reads `cmd_vel_nav` directly:

```
controller / recoveries -> cmd_vel_nav -> localisation_watchdog (smoothing + stop box + health checks) -> car
```

- **Throttle steps:** `car_control` has no in-between speeds, only steps: stop, 104 for 0.1–0.5 m/s and 105 for 0.5–1.0 m/s (`speeds.throttle_steps`). So the watchdog sends whole steps instead of a ramp:
  - The car starts at 104 at once.
  - It goes up to 105 only after the controller has wanted it for `step_up_delay` (0.5 s), so a short straight between turns doesn't cause a burst of 105 then 104.
  - Slowing down and stopping happen at once.
  - At 105, commands up to `step_hysteresis` (0.05 m/s) below 0.5 stay at 105, so the throttle doesn't flicker while the controller hovers near the boundary.
  - It never sends 0–0.1 m/s, where the driver keeps its last throttle.
  - Speed is capped at `max_linear_vel`. Set `throttle_steps: [0.0]` to get the old `max_accel` / `max_decel` ramp back.
- **Steering:** the curvature (steering ÷ speed) is kept whatever speed is sent, so the car follows the controller's arc. It goes through a `steering_time_constant` (0.1 s) low-pass so the controller's 20 Hz wobble doesn't shake the servo. When the car is standing still there is no lag.
- **Fewer needless stops:**
  - A too-uncertain pose has to last `pose_grace` (0.3 s) before it stops the car. One noisy message doesn't; a stale or malformed pose stops it at once.
  - After any safety stop, the car waits `resume_delay` (0.3 s) of all-clear before moving again, so a flickering check gives one stop instead of stop-go-stop.
  - Safety stops are never delayed or ramped.
- **Stop box:** at most the same polygon as Humble's `PolygonStop`: the footprint extended `stop_front_extension` (0.30 m) forward. Only points within the **braking distance at the current speed** plus 5 cm past the bumper count, and never less than 10 cm. That's about 0.30 m at full speed and about 0.10 m when crawling, so a slow car can still turn away from something close ahead instead of freezing next to it. The car stops while **more than 3** camera points between 5 cm and 1.5 m above `base_link` count. Points are moved into `base_link` with TF. If that transform is missing, the cloud counts as stale and the car stops.
- **CPU:** the watchdog uses every 4th point (`cloud_stride`). If the full ZED cloud is too heavy for the Jetson, point `cloud_topic` at a downsampled cloud.

Run on the Jetson:

```bash
source /opt/ros/foxy/setup.bash
cd <repo root> && colcon build --packages-up-to first_responder_navigation && source install/setup.bash
ros2 launch first_responder_navigation navigation.launch.py arena_zones:=$HOME/arena_zones.yaml   # distro picked from $ROS_DISTRO
```

## Reversing

The car reverses as fast as it drives forwards, but it has **no rear camera**. Everything below follows from that.

### Planned reverse routes (Foxy, `reversing.planned: true`)

- **Planner:** Smac plans Reeds-Shepp routes (forward and reverse) instead of forward-only Dubins. Reversing costs `reversing.penalty` (3.0) times as much as driving forwards, so the planner only reverses when it clearly saves distance. A typical case is backing out of a spot near a wall instead of driving a long loop. Path smoothing is off, because Foxy's smoother loses each pose's heading, and the heading is what marks a reverse section.
- **Follower:** Foxy's RPP can't reverse; it would drive a reverse section forwards. So the behaviour tree sends `FollowPath` to `path_follower` (`server_name="follow_path_reversing"`, added at launch). `controller_server` keeps running for the local costmap. The follower:
  - splits the route where its direction changes;
  - follows each section with pure pursuit, using a lookahead point ahead of the car or behind it;
  - at each change of direction, stops for `cusp_pause` (0.5 s), then drives the next section.

  It publishes `/lookahead_point` like RPP does. Its lookahead, speeds, goal tolerances and progress limits are copied from `FollowPath` and the checkers, so there's one place to tune them.
- **Reverse section limits:**
  - Reverse sections are driven at `backup_speed` (the watchdog then uses the slowest reverse throttle step).
  - A route that reverses more than `reversing.max_section` (1.0 m) in one go is refused.
  - A replanned route that would flip direction mid-section is skipped, so the car finishes the section it's on instead of stop-going. A new goal is always taken.
- **Blind collision check:** before every command, the follower checks the arc it is about to drive, with the whole footprint:
  - against the local costmap's lethal cells;
  - when reversing, also against the **global** costmap, where unknown counts as blocked. Foxy's local costmap counts unknown space as free.

  If the arc is blocked, the follower stops and fails the goal, and the behaviour tree recovers and replans. With no costmap yet, it won't reverse at all. The planner already avoids unknown space (`allow_unknown: false`), so this catches anything that changed since planning.
- **`reversing.planned: false`:** routes go back to forward-only with RPP; only the BackUp recovery reverses.
- **Humble:** routes stay forward-only (launch warns). Humble's RPP could reverse (`allow_reversing`), but that isn't set up.

### Recovery (both versions)

- **When:** a goal fails (no path, or the car is stuck). The behaviour tree clears the costmaps, waits 2 s, backs up **0.4 m** straight at 0.15 m/s, then replans. It does this once per goal, then fails the goal back to the Mission Controller.
- **Limits:** the speed is capped by `speeds.backup_speed` and the distance by `speeds.max_backup_distance` (0.5 m). Launch checks both, and checks that the distance has the right sign for the ROS version.
- **Safety behind the car:** BackUp stops early if the local costmap shows a collision. The local costmap includes Mapping's `/map`, so it knows the walls and obstacles behind the car.

### Watchdog backstop (any reversing)

- **Throttle:** reverse uses the same throttle steps as forward, mirrored, but the watchdog only ever uses the **slowest** reverse step, capped at `backup_speed`. Going between forward and reverse always stops first.
- **Distance:** once the car has reversed `derived.max_reverse_distance` in one go (the longer of BackUp and `reversing.max_section`, plus 0.1 m), measured on the localisation pose, the watchdog stops it until the controller drives forwards again. Without a pose position the limit is `max_reverse_time`. This matters on Foxy, where BackUp never times out.
- **Stop box:** it blocks forward motion only. Backing away from an obstacle in front is allowed. A bad pose, a stale camera or missing commands still stop the car in either direction.

### Not changed yet

- **Travel-time estimates** (`cost_service`) and the approach check still assume forward-only driving. Goals the car could reach by reversing may still be reported as `UNREACHABLE`, and times for routes that reverse are overestimates. Both are on the cautious side.
- **The `hybrid_astar` prototype** is still forward-only.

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

## Turning-radius margin

The planner, the Cost Service and the launch checks use `minimum_turning_radius × turning_radius_margin` (0.9 m × 1.2 = 1.08 m). The simulator and the real car turn at 0.9 m. Planning right at the car's limit left the controller no steering in reserve. In a model of pure pursuit with the steering capped, starting 6° off a 0.9 m planned turn ran 8.7 cm wide with the steering pinned for the whole turn. Leaving a viewpoint that faces an obstacle, "wide" means straight at it. With a 1.08 m plan it ran 2.2 cm wide. The cost is that a few tight spots become unreachable. The watchdog logs `controller asked for a ... m turn` whenever the controller asks for more steering than the car has.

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

## Pre-flight check on the car

```bash
ros2 run first_responder_navigation check_robot                       # topics, rates, frames, pose confidence, driver
ros2 run first_responder_navigation check_robot --robot-config ~/robot_jetson.yaml
```

It reads topic and frame names from `robot.yaml`, listens for 5 s, and prints OK, WARN or FAIL per check, with what to change. When a topic is missing, it lists the topics of the right type that do exist. It sends nothing to the car.

## Mock mission (test navigation without mission_control)

`mock_mission` sends the same requests as Ryan's controller, over the same topics, service and action. It runs on Foxy and Humble.

```bash
ros2 run first_responder_navigation mock_mission estimate           # time to every viewpoint, fastest first
ros2 run first_responder_navigation mock_mission tour               # best order to visit them all, with leg times
ros2 run first_responder_navigation mock_mission go 1.5 0.0 0       # drive to one pose (yaw in rad; --deg for degrees)
ros2 run first_responder_navigation mock_mission run --log runs.csv # greedy loop like mission_control
# --goals "x,y,yaw x,y,yaw"  instead of exploration/viewpoints;  --start x,y,yaw  instead of localization/pose
# namespace: append  --ros-args -r __ns:=/robot
```

- **`estimate`** prints each reply's latency and flags any reply slower than mission_control's 1 s timeout.
- **`go`** and **`run`** log each goal's estimate against the actual drive time. That is the data for checking the travel-time model.
- **`go`** and **`run`** also print how closely the car followed the plan, and log it: the largest and mean distance from the current plan, and the largest from the goal's first plan (the one Foxglove shows when the goal starts). [plan_follow.py](first_responder_navigation/plan_follow.py) does the maths.
- **`tour`** asks for every pair of points (the start and the goals). The fields are cached per start point, so this costs one search per point. For up to 12 goals it finds the exact best order; above that it uses nearest-neighbour then 2-opt. Times differ by direction, so the order takes direction into account. Mission control can do the same with the existing `EstimateTravelTime` service; no interface change is needed.

## Real-car test on a virtual course

[scripts/robot_test.sh](../scripts/robot_test.sh) makes the real car drive navigation's plans through a **simulated course** on an empty floor, so you can check in Foxglove that the car follows the plan. Localisation and Mapping are stood in by `odom_localisation`:

- it takes ZED odometry, counting the first message as the start pose;
- it publishes `localization/pose` with a fixed covariance and the `map → odom` TF;
- it publishes a `/map` with **virtual obstacles** (the `obstacles` parameter), also shown as red boxes on `virtual_obstacles`.

The pose drifts, so this is for testing control, not for the competition.

```bash
# Starts the micro-ROS agent, car_control and the ZED if they are not running (car domain 0).
# Mission control must not run: mock_mission sends the goals.
bash robot_test.sh check                  # no motion
bash robot_test.sh wheels                 # car on blocks: forward, left, right, stop
bash robot_test.sh                        # COURSE=open: loop of quarter turns back to the start mark
COURSE=detour bash robot_test.sh          # swerve round a virtual box and come back
COURSE=arena SEED=2 bash robot_test.sh    # the simulator's 9 x 6.4 m arena: viewpoints, then the exit
bash robot_test.sh stop                   # stop navigation, send zero velocity
bash robot_test.sh down                   # also stop car_control, the ZED and the micro-ROS agent
```

If the ZED already publishes `map → odom` (the wrapper's default `publish_map_tf`), the stand-in uses the ZED's pose instead, and resets the ZED's tracking so the start mark is (0, 0).

Ctrl+C is the stop button: it cancels the goal, stops navigation and sends zero velocity, because `car_control` holds the last command it received. Results go to `~/robot_test_results/<date-time>/`: a summary, logs, and `drives.csv` with the estimate, actual time and plan deviation for each goal.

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
| Map origin | **The organisers fix (0,0)**, e.g. the green mat. `make_arena_zones --origin green` puts (0,0) at that zone's centre. Still unknown: the mat's centre or a corner, and which way +x and +y point. | Organisers; then Kiran (map frame) and Maryse (localisation) |
| Exit success | Nav2 needs the goal pose within 0.30 m and 1.0 rad (0.30 m is the most that keeps the whole car inside a 1.5 m zone at any heading). Scoring only needs the whole car inside the zone, so mission control could count that as the exit reached even if Nav2 is still settling. | Ryan |
| Corner zone size | 1.5 m (scoring sheet §4.4). Mapping's `arena.yaml` has `sheet_size_m: 1.0` ("rules say about 1 m"), from the older brief. | Kiran |
| Viewpoints the car can't reach | In simulated arenas, about 1 in 3 viewpoints 1 m from an obstacle were hard or impossible for a forward-only car with a 0.9 m turning radius, mostly close to a wall and facing away from it. The Cost Service reports the clear cases as `UNREACHABLE`. It would be better if Mapping's viewpoint chooser kept only poses with clear space behind them (one turning radius of arc). | Kiran |
| `/map` QoS | `map_subscribe_transient_local: true`, matching Mapping's README (transient local) | Kiran |
| Watchdog thresholds | `max_xy_std 0.15 m`, `max_yaw_std 0.20 rad` | Maryse |
| Exit signal for keep-out | Uses `perception/exit_clue` directly, with the same rule as the Mission Controller (first clue for this run that isn't the start zone). An explicit "exit chosen" signal would be cleaner, but it would be a contract change. | Ryan |
| Package maintainer email | `todo@example.com` in package.xml and setup.py | You |

`first_responder_navigation/dubins.py` is a copy of `../hybrid_astar/dubins.py`, because a ROS package must be self-contained. A test fails if the two drift apart.
