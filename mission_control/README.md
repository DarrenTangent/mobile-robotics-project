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

_Owner: please add setup, nodes and topics._
