# navigation_stack

**Owner:** Darren

Drives the car autonomously to each goal pose sent by the Mission Controller, without bumping into anything, and reports whether the goal succeeded, failed, or was cancelled. The Mission Controller handles leg and run timeouts. It also runs a **Cost Service**, which estimates the driving time to candidate goals and to each exit zone.

Built on **ROS 2 Nav2** with:

- **Costmaps:** global (from `/map`) and local (from the ZED point cloud), with inflation and keep-out zones.
- **Smac Hybrid-A\* planner:** Dubins motion model, forward driving only.
- **Regulated Pure Pursuit controller.**
- **Collision Monitor:** the last safety layer before commands reach the car.
- **Behaviour tree:** no spin recovery, and a localisation watchdog.

## Contents

| Folder | What it holds |
| --- | --- |
| [first_responder_navigation/](first_responder_navigation/) | The ROS 2 Humble package: Nav2 config, launch, Cost Service, keep-out mask and localisation watchdog |
| [navigation_sim/](navigation_sim/) | ROS 2 stand-in world (map, pose, camera, perception, car) to run a full mission with Nav2 and the Mission Controller in WSL, and count bumps |
| [vehicle_calibration/](vehicle_calibration/) | ROS 2 package that drives supervised test runs and records the measured points for `math_model/` |
| [math_model/](math_model/) | Fits turning-radius, acceleration and deceleration curves from measured points, to tune the Nav2 parameters |
| [hybrid_astar/](hybrid_astar/) | Python prototype of the Smac Hybrid-A* planner (forward-only Dubins) with random test arenas, for tuning and testing planner parameters without ROS |

## Interfaces

| Direction | ROS 2 interface | With |
| --- | --- | --- |
| In / Out | `navigate_to_pose` action, `nav2_msgs/action/NavigateToPose` | Mission Controller sends a goal pose in `map` and receives feedback and a result. |
| In / Out | `navigation/estimate_travel_time` service, [`first_responder_interfaces/srv/EstimateTravelTime`](../first_responder_interfaces/srv/EstimateTravelTime.srv) | Mission Controller sends start and goal poses in `map` and receives a status and, on success, a driving duration. |
| In | `/map` topic, `nav_msgs/msg/OccupancyGrid` | Mapping supplies the arena occupancy grid to the global costmap. |
| In | `localization/pose` topic, `geometry_msgs/msg/PoseWithCovarianceStamped` | Localisation supplies the uncertainty estimate for the watchdog. |
| In | TF2 chain `map → odom → base_link` | Localisation supplies the transforms used for planning and control. |
| In | ZED 2 point cloud, `sensor_msgs/msg/PointCloud2` | Camera supplies obstacle observations. The topic name and sensor frame depend on the ZED launch configuration. |
| Out | Planned `cmd_vel` handoff through the Collision Monitor to the steering and throttle adapter | The RC car receives the final drive commands. Confirm the command topic and message type with the car driver. |

The two Mission Controller endpoints are relative to the robot namespace. A travel estimate must honor the supplied start pose, which may be a hypothetical viewpoint. It leaves the active navigation goal untouched. Only `OK` carries a duration. The service can also return `UNREACHABLE`, `NOT_READY`, or `INVALID_REQUEST`. The Mission Controller adds scan time separately.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for message semantics, QoS, and test commands.

## Planning test on the Jetson (no car needed)

[scripts/planning_test.sh](scripts/planning_test.sh) runs everything in one terminal. The simulator stands in for the camera, map, localisation and car, so only the planning runs on the Jetson. It uses `ROS_DOMAIN_ID` 42 and `ROS_LOCALHOST_ONLY=1`, so nothing reaches the real car.

```bash
curl -sO https://raw.githubusercontent.com/DarrenTangent/mobile-robotics-project/feat/navigation_package/navigation_stack/scripts/planning_test.sh
bash planning_test.sh build     # clone Ryan's and our branch into ~/planning_test_ws and build
bash planning_test.sh           # test 2 (benchmark) then test 1 (mission control run); prints PASS/FAIL
```

Results and logs go to `~/planning_test_results/`.
