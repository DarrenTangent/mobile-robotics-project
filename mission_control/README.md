# mission_control

**Owner:** Ryan

The Mission Controller runs the search-and-rescue mission. It picks which viewpoint or zone to visit next, selects the exit from the detected star color, and decides when to leave.

## Interfaces

| Role | Endpoint | ROS 2 type |
| --- | --- | --- |
| Subscriber | `localization/pose` | `geometry_msgs/msg/PoseWithCovarianceStamped` |
| Subscriber | `exploration/viewpoints` | `geometry_msgs/msg/PoseArray` |
| Subscriber | `perception/standee_detections` | `first_responder_interfaces/msg/StandeeDetection` |
| Subscriber | `perception/reported_targets` | `first_responder_interfaces/msg/ReportedTargets` |
| Subscriber | `perception/exit_clue` | `first_responder_interfaces/msg/ExitClue` |
| Service client | `navigation/estimate_travel_time` | `first_responder_interfaces/srv/EstimateTravelTime` |
| Action client | `navigate_to_pose` | `nav2_msgs/action/NavigateToPose` |
| Publisher | `mission/status` | `first_responder_interfaces/msg/MissionStatus` |
| Publisher | `mission/manual_control` | `std_msgs/msg/Bool`: `true` only in PREMAPPING. See [car_control](../car_control/README.md). |
| Service | `mission/start`, `mission/stop`, `mission/reset`, `mission/premap_start`, `mission/premap_stop` | `std_srvs/srv/Trigger` |
| Service client | `mapping/premap_start`, `mapping/premap_stop` | `std_srvs/srv/Trigger` |

The package targets the car's Jetson: ROS 2 Foxy with Python 3.8. It also runs on Humble.

The controller estimates travel from explicit start and goal poses in `map`, including routes that start at a future viewpoint. It sends one navigation goal at a time, uses action feedback and results to track progress, and manages its own leg and run deadlines.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for message semantics and test commands.

## Start zone

Configure the four fixed colored zones as red_zone_bounds, blue_zone_bounds,
green_zone_bounds, and yellow_zone_bounds. Each is a list of four metre values
in the arena map frame, ordered as [min_x, min_y, max_x, max_y]. This is arena
geometry shared by all attempts. While READY, the controller tracks the zone
that uniquely contains the localized robot position. `mission/start` is refused
if the pose falls outside the zones, matches multiple zones, or is older than
`pose_timeout_seconds` (default 1). The run keeps the zone it started in. The
localization map must already be aligned with the arena.

The operator can instead declare the start, from the dashboard's Start position
panel or with the parameters `start_zone` (red, blue, green or yellow; empty to
clear) and `start_heading_deg` (map frame, counterclockwise from +x), e.g.
`ros2 param set /mission_controller start_zone red`. Only in READY. The
controller then fixes the start zone to the declared one, ignoring the pose, and
publishes the zone centre with that heading on `initialpose`, so localization
restarts there. It also latches the declared start on `mission/start_pose`
(`geometry_msgs/PoseStamped`; an empty `frame_id` means none). A reset keeps the
declaration and publishes `initialpose` again; clearing it returns to inferring
the zone from the pose.

By default (`require_declared_start`, true) `mission/start` is refused until a
start is declared: on the real car localization knows where the car started
only from the declaration, so a zone inferred from its pose could be wrong, and
so would every reported standee position. Simulations, whose pose is true, set
it to false.

## Start, stop, and reset

The controller waits in READY until `mission/start`. `mission/stop` cancels
the active goal and keeps the run's results. `mission/reset` clears a stopped or
finished run for the next attempt. From READY, `mission/premap_start` asks
mapping to start recording the prior map while the car is driven by hand, and
`mission/premap_stop` asks it to save. The controller is PREMAPPING from the
start request until mapping confirms the stop, and refuses runs meanwhile. The [operator controls](operator-controls.md)
describe the rules. The [mission dashboard](dashboard-design.md) shows the state
and sends these commands from a browser.

## Exit approach

The course accepts entry at any orientation once the entire car is inside the
correct zone. Configure each exit goal as an interior point and a reference
heading. The controller requests three estimates in the quadrant that points
from the arena interior toward the exit corner. It samples both edges and
uses the reference heading if strictly inside the quadrant, or the midpoint
otherwise. For an upper-right exit with reference yaw zero, the candidates
are 0, 45, and 90 degrees. It sends the quickest reachable pose. Use a
point that fits the car's footprint at each candidate heading. A route that
requires a final turn outside this quadrant may need more candidates.

## Exit or search

The mission clock starts when the controller sends its first navigation goal.
At `deadline_seconds` (default 600) of elapsed time it cancels any pending
estimate or goal and stops with the outcome `deadline_reached`.

After the star is read, the controller compares exiting now with one more
search leg, as in the [decision model](../docs/mission-controller-mdp.md). A
leg wins if its expected target points plus exit points beat exiting now, and
if it reaches the exit by the deadline in at least `min_arrival_probability`
(default 0.9) of the `drive_time_ratios` samples. Each ratio is one observed
actual-to-estimated drive time; `.inf` is a failed drive. The default `[1.0]`
trusts the estimates. To estimate how many targets remain, the controller uses
the report node's current-run count. It counts distinct standee detections until
a report arrives. The dashboard shows each reported class and position and marks
the targets on a map in the same frame.

## Practice with remote control

Use the [RC test instructions](rc-test.md) to drive the real car through a mission
with a gamepad. The controller picks a mock search viewpoint, reads live perception
and selects an exit. The operator drives each leg and confirms arrival.

## Run with mocks

On the Jetson, from the repository checkout:

```bash
cd ~/rc_ws/mobile-robotics-project
source /opt/ros/foxy/setup.bash
colcon build --packages-up-to mission_control
source install/setup.bash
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=177 ros2 launch mission_control mock_demo.launch.py
```

The demo runs under the `mock_mission` namespace and starts the dashboard on `127.0.0.1:8080`. With [`tailscale serve` set up](dashboard-design.md#https-through-tailscale), open `https://<jetson>.<tailnet>.ts.net/` from any device on the tailnet and press Start. On the Jetson itself, `http://127.0.0.1:8080` also works. To start from a terminal instead:

```bash
ros2 service call /mock_mission/mission/start std_srvs/srv/Trigger
```

The mock publishes the starting pose and two candidate viewpoints, marks one viewpoint unreachable, and reveals a blue star after the controller reaches the other. The mock blocks the reference exit heading so the controller picks another approach. Look for `Sending search viewpoint goal`, `Exit clue: blue`, and `Navigation outcome: exit_goal_reached`. Press Reset on the page, or call `mission/reset`, to run again. Press Ctrl+C to stop the demo.

To run only the dashboard next to a controller in the `robot` namespace:

```bash
ros2 launch mission_control dashboard.launch.py namespace:=robot
```

The mock reports action success at the selected pose.

To run the integration test:

```bash
colcon test --packages-select mission_control
colcon test-result --test-result-base build/mission_control --verbose
```
