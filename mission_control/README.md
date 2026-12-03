# mission_control

**Owner:** Ryan

The Mission Controller runs the search-and-rescue mission. It picks which viewpoint or zone to visit next, selects the exit from the detected star color, and decides when to leave.

## Interfaces

| Role | Endpoint | ROS 2 type |
| --- | --- | --- |
| Subscriber | `localization/pose` | `geometry_msgs/msg/PoseWithCovarianceStamped` |
| Subscriber | `exploration/viewpoints` | `geometry_msgs/msg/PoseArray` |
| Subscriber | `perception/standee_detections` | `first_responder_interfaces/msg/StandeeDetection` |
| Subscriber | `perception/exit_clue` | `first_responder_interfaces/msg/ExitClue` |
| Service client | `navigation/estimate_travel_time` | `first_responder_interfaces/srv/EstimateTravelTime` |
| Action client | `navigate_to_pose` | `nav2_msgs/action/NavigateToPose` |

The controller estimates travel from explicit start and goal poses in `map`, including routes that start at a future viewpoint. It sends one navigation goal at a time, uses action feedback and results to track progress, and manages its own leg and run deadlines.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for message semantics and test commands.

## Start zone

Configure the four fixed colored zones as red_zone_bounds, blue_zone_bounds,
green_zone_bounds, and yellow_zone_bounds. Each is a list of four metre values
in the arena map frame, ordered as [min_x, min_y, max_x, max_y]. This is arena
geometry shared by all attempts. The controller records the first zone that
uniquely contains the localized robot position and keeps that zone for the run.
It waits if the pose falls outside the zones or matches multiple zones. The
localization map must already be aligned with the arena.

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
trusts the estimates. A leg's expected target points come from
`MissionController.target_gain`, which returns 0 until perception supplies a
report set, so for now the controller always exits after the star.

## Run with mocks

From a terminal in the Ubuntu-22.04 ROS workspace:

```bash
cd ~/mobile_robot_ws
source /opt/ros/humble/setup.bash
colcon build --base-paths src/mobile-robotics-project --packages-up-to mission_control
source install/setup.bash
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=177 ros2 launch mission_control mock_demo.launch.py
```

The demo runs under the `mock_mission` namespace. The mock publishes the starting pose and two candidate viewpoints, marks one viewpoint unreachable, and reveals a blue star after the controller reaches the other. The mock blocks the reference exit heading so the controller picks another approach. Look for `Sending search viewpoint goal`, `Exit clue: blue`, and `Navigation outcome: exit_goal_reached`. Press Ctrl+C to stop the demo.

This first version ranks reachable viewpoints by driving time, keeps the latest standee observation, and heads for the configured exit after finding the clue. The mock reports action success at the selected pose. Standee reports and their target value, report persistence, and full-footprint exit verification are planned for later iterations.

To run the integration test:

```bash
colcon test --base-paths src/mobile-robotics-project --packages-select mission_control
colcon test-result --test-result-base build/mission_control --verbose
```
