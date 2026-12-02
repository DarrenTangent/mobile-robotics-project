# navigation_stack

**Owner:** Darren

Drives the car autonomously to each goal pose sent by the Mission Controller, without bumping into anything, and reports back whether it succeeded, failed, was cancelled or timed out. It also runs a **Cost Service**, which estimates the driving time to candidate goals and to each exit zone.

Built on **ROS 2 Nav2** with:

- **Costmaps:** global (from `/map`) and local (from the ZED point cloud), with inflation and keep-out zones.
- **Smac Hybrid-A\* planner:** Dubins motion model, forward driving only.
- **Regulated Pure Pursuit controller.**
- **Collision Monitor:** the last safety layer before commands reach the car.
- **Behaviour tree:** no spin recovery, and a localisation watchdog.

## Contents

| Folder | What it holds |
| --- | --- |
| [math_model/](math_model/) | Fits turning-radius, acceleration and deceleration curves from measured points, to tune the Nav2 parameters |
| [hybrid_astar/](hybrid_astar/) | Python prototype of the Smac Hybrid-A* planner (forward-only Dubins) with random test arenas, for tuning and testing planner parameters without ROS |

## Interfaces

| Direction | Interface | With |
| --- | --- | --- |
| In | `NavigateToPose` action | Mission Controller |
| In | Cost Service (custom `.srv`, TBD) | Mission Controller |
| In | `/map` occupancy grid | Mapping |
| In | `map → odom → base_link` TF | Localisation |
| In | ZED 2 point cloud | Camera |
| Out | `cmd_vel` → steering / throttle | RC car |

Topic names, frame IDs and the `.srv` definition are **not agreed yet**. Until they are, placeholders live in one config file.

See [CLAUDE.md](../CLAUDE.md) for the full design and priorities.
