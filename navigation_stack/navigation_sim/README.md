# navigation_sim (ROS 2 Humble): test the whole mission without the car

A stand-in world, so the navigation stack and Ryan's Mission Controller can run a full mission in WSL. It replaces only what the other packages and the car would provide. **Never launch it with the real car.**

| Stands in for | Provides |
| --- | --- |
| Mapping (Kiran) | `/map` (transient local) and `exploration/viewpoints`: poses 1 m from each obstacle group, facing it |
| Localisation (Maryse) | TF `map → odom → base_link`, `localization/pose` with covariance, and odometry on `topics.odom` (`/zed/zed_node/odom`) |
| ZED camera | A point cloud in `base_link`: forward only, 110° field of view, 0.3–3 m (blind behind, like the real camera) |
| Perception (Koko) | `perception/standee_detections` for standees in view, and `perception/exit_clue` once the star standee is within 2 m and in view |
| Car and driver | Reads the command topic. Speed follows the command within the accel and brake limits, and turns are clamped to the minimum turning radius. It can't turn on the spot, and holds the last command like the real driver. |
| Referee | Counts bumps (`sim/bumps`, and an `ERROR` line per bump). Logs `RUN ENDS` when the whole car stops inside a zone, saying whether it's the correct exit. |

Arenas follow the scoring sheet:
- the four 0.76 × 1.07 m corner zones from the shared zone file, in Mapping's court frame (origin at the red corner, +x towards yellow, +y towards green);
- 3–5 obstacles;
- 12 standees leaning on obstacle faces, at least 1 m from every zone;
- groups (an obstacle plus its leaning standees) at least 0.8 m apart;
- one standee carries the star for a random non-start exit.

Car size and speeds come from `first_responder_navigation/config/robot.yaml`.

## Run

```bash
colcon build --packages-up-to navigation_sim mission_control   # mission_control: Ryan's branch, if checked out
source install/setup.bash

ros2 launch navigation_sim sim.launch.py               # random arena, full mission
ros2 launch navigation_sim sim.launch.py seed:=7       # same arena every time
ros2 launch navigation_sim sim.launch.py with_mission:=false   # navigation only
ros2 launch navigation_sim sim.launch.py start_zone:=blue      # start in another zone (default red), at its centre

rviz2   # Fixed Frame: map. Add /map, /global_costmap/costmap, /plan, /local_costmap/costmap,
        # the point cloud, polygon_stop / polygon_slowdown. "2D Goal Pose" sends a goal.
ros2 topic echo /sim/bumps
```

With the Mission Controller, a good run logs these lines in order:
1. `start zone inferred`;
2. `Sending search viewpoint goal`, one or more times;
3. `star seen: exit is …` and `lifting its keep-out`;
4. `Sending exit goal`;
5. `RUN ENDS: … CORRECT exit, bumps=0`.

## What it doesn't model

- **Perfect localisation and perfect obstacle shapes.** Odometry drift, depth noise and camera latency are not modelled, so a clean sim run is necessary but not sufficient.
- **No standee recognition.** The class is random, and perception sees anything in the field of view, with no occlusion.
- **Bumps stop the car.** In the real arena the car might push the object instead.

## Tests

The world rules, car motion and camera field of view are tested without ROS:

```bash
python -m unittest discover -s test -v
```

The node and launch file have not been run under ROS yet.
