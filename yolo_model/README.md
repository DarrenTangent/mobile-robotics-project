# yolo_model

**Owner:** Koko

YOLO detection of the standee targets in the ZED 2 camera images. The class labels are `SAFE`, `INJURED`, `HOSTAGE` and `THREAT` (see [challenge requirements](../docs/challenge-requirements.md)).

## Interfaces

- Publishes `perception/standee_detections` (`first_responder_interfaces/msg/StandeeDetection`) for the Mission Controller. Each detection includes the ground-plane position in `map`, the standee class, and the image capture timestamp.
- Publishes `perception/exit_clue` (`first_responder_interfaces/msg/ExitClue`) when perception reads the colored star. The message carries the color and capture time. The Mission Controller uses the color to select the exit.
- The Navigation Stack does not use detections directly. Standees reach Navigation as obstacles in the costmaps.

See the [shared ROS 2 contracts](../first_responder_interfaces/README.md) for the message definitions and delivery conventions.

_Owner: please add the model, training data notes and the inference node._
