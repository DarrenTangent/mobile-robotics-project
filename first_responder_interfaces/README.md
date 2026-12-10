# ROS 2 mission contracts

Build this package with ROS 2 Foxy on the car's Jetson, or with Humble. Each teammate can implement their node against these contracts while the others use test fixtures or their own stand-ins.

## Endpoints

| Owner | Endpoint | Type | Delivery |
| --- | --- | --- | --- |
| Maryse · Localization | `localization/pose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | Reliable, volatile, keep last 10 |
| Kiran · Mapping | `/map` | `nav_msgs/msg/OccupancyGrid` | Match the mapping publisher and Nav2 static layer configuration |
| Kiran · Mapping | `exploration/viewpoints` | `geometry_msgs/msg/PoseArray` | Reliable, transient local, keep last 1 |
| Koko · Perception | `perception/standee_detections` | [StandeeDetection](msg/StandeeDetection.msg) | Reliable, volatile, keep last 10 |
| Koko · Perception | `perception/reported_targets` | [ReportedTargets](msg/ReportedTargets.msg) | Reliable, transient local, keep last 1 |
| Koko · Perception | `perception/exit_clue` | [ExitClue](msg/ExitClue.msg) | Reliable, volatile, keep last 10 |
| Koko · Perception | `perception/sheet_detections` | [SheetDetection](msg/SheetDetection.msg) | Reliable, volatile, keep last 10 |
| Koko · Perception | `sensor/landmark_observations` | `std_msgs/msg/Float32MultiArray` | Reliable, volatile, keep last 5 |
| Darren · Navigation | `navigation/estimate_travel_time` | [EstimateTravelTime](srv/EstimateTravelTime.srv) | Default ROS service QoS |
| Darren · Navigation | `navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | Default Nav2 action QoS |
| Ryan · Mission Control | `mission/status` | [MissionStatus](msg/MissionStatus.msg) | Reliable, transient local, keep last 1 |
| Ryan · Mission Control | `mission/start`, `mission/stop`, `mission/reset`, `mission/premap_start`, `mission/premap_stop` | `std_srvs/srv/Trigger` | Default ROS service QoS |
| Kiran · Mapping (proposed) | `mapping/premap_start`, `mapping/premap_stop` | `std_srvs/srv/Trigger` | Default ROS service QoS |
| Ryan · Mission Control | `mission/manual_control` | `std_msgs/msg/Bool` | Reliable, volatile, keep last 1, at 2 Hz. `car_control` lets the gamepad drive only while it receives `true`, which the controller sends only in PREMAPPING. |

Names without a leading slash are relative to the robot namespace. Use the same namespace when launching each package. The occupancy grid uses the absolute topic `/map`. All spatial fields are in the right-handed `map` frame, aligned with the course frame for scoring. Coordinates are in metres. Encode heading as the yaw in a unit quaternion. Use ROS timestamps for messages and a monotonic clock for the scored run duration.

## Message and service semantics

- **Pose.** Publish the pose of `base_link` in `map` with the estimate timestamp and covariance. Covariance uses ROS’s row-major 6 × 6 ordering of x, y, z, roll, pitch, yaw. Navigation uses it for the localisation watchdog. Publish `map → odom → base_link` for coordinate transforms and assign one publisher to each transform.
- **Occupancy grid.** Publish the arena grid in `map`. Preserve unknown cells as `-1` for Navigation’s static layer.
- **Viewpoints.** Publish a full snapshot. Each pose gives a stopping position and the heading for the camera view. An empty array clears the candidates. The controller treats all entries as proposals until Navigation checks reachability.
- **Standee detections.** Publish each standee position in `map` with the image capture timestamp. Repeated sightings can update the same track. A detection with class `UNKNOWN` can update its position.
- **Reported targets.** The report node publishes the full list selected for the judges' file. The list carries the run ID, voted classes, and estimated positions in map-frame metres. An empty list clears the report on reset. Mission Control uses reports for its current run.
- **Exit clue.** Publish the star color when read. Subscribe before starting the run and discard clues from earlier runs. A value of `UNKNOWN` cannot select an exit. The controller rejects the assigned start zone as an exit.
- **Sheet detections.** Publish one message per floor sheet colour seen in a frame, the most confident box of that colour, with the image capture timestamp. `x` and `y` are the sheet centre in metres in `header.frame_id`, `odom` by default because the map does not exist while premapping. `color` uses the ExitClue numbering. `confidence` is the detector score from 0 to 1. Mapping consumes these to place the corner exit squares.
- **Landmark observations.** Publish a flat array of triples `[id, range_m, bearing_rad, ...]`, one triple per floor sheet seen in a frame, measured from `base_link`. `id` is the sheet colour in the ExitClue numbering (1 to 4). Bearing is positive to the left. The array carries no header, so subscribers take the receipt time as the observation time. Localisation's EKF uses these as landmark measurements.
- **Travel estimate.** Send an explicit start and destination pose. The start can be a hypothetical viewpoint. The goal heading is part of the request. For an exit, request a goal pose that places the entire car inside the zone. Return a non-negative driving duration only with `OK`. Return `UNREACHABLE` when planning finds no feasible route, `NOT_READY` when the stack cannot estimate yet, or `INVALID_REQUEST` for malformed poses or an unsupported frame. Estimating leaves the active navigation goal untouched. The controller adds scan time and skips timed-out or superseded estimates.
- **Navigation goal.** Send one pose at a time and await the result asynchronously. When changing goals, request cancellation and wait for the previous goal to terminate. The controller checks full footprint containment to decide whether the exit was completed.
- **Premapping (proposed).** The Mission Controller calls `mapping/premap_start` when the operator starts premapping. Mapping answers `success` once it is recording, or `success: false` with a reason, for example no point cloud. The controller calls `mapping/premap_stop` when the operator stops. Mapping answers once the recording is saved. Put the saved file path or a short summary in `message`, since the controller logs it to the dashboard. The controller waits 5 s for the start answer and 30 s for the stop answer. After a missed start answer it returns to READY. After a missed or refused stop answer it keeps premapping, so the operator can retry. Refuse a start while already recording and a stop while not recording. Runs cannot start while premapping.

## Work in parallel

1. Review changes to shared types and endpoint semantics in a contracts pull request. Describe which producers and consumers have to change.
2. Branch each ROS package from the same contract revision. Use stand-ins for the nodes you depend on and replace them as teammates' packages become available.
3. Run the contract tests on each interface change. For a new provider, add a check that exercises your real node against the same contract.

From the repository root with ROS 2 (Foxy on the Jetson, or Humble) and the package dependencies installed:

```bash
source /opt/ros/foxy/setup.bash  # or humble
colcon build --packages-select first_responder_interfaces
source install/setup.bash
colcon test --packages-select first_responder_interfaces
colcon test-result --verbose
```

The tests use stand-in ROS nodes on a local domain. They check message delivery including pose covariance, late receipt of a retained viewpoint snapshot, a travel estimate from a hypothetical pose, service failure statuses, and a Nav2 goal and result. Run the same handoffs with each team's real node during integration.

## References

- [ROS 2 Humble custom interfaces](https://github.com/ros2/ros2_documentation/blob/humble/source/Tutorials/Beginner-Client-Libraries/Custom-ROS2-Interfaces.rst)
- [ROS 2 Humble QoS](https://github.com/ros2/ros2_documentation/blob/humble/source/Concepts/Intermediate/About-Quality-of-Service-Settings.rst)
- [ROS coordinate frames, REP 105](https://reps.openrobotics.org/rep-0105/)
- [Nav2 Humble NavigateToPose action](https://github.com/ros-navigation/navigation2/blob/humble/nav2_msgs/action/NavigateToPose.action)
