# yolo_model

**Owner:** Koko

YOLO detection of the standee targets in the ZED 2 camera images. The class labels are `SAFE`, `INJURED`, `HOSTAGE` and `THREAT` (see [challenge requirements](../docs/challenge-requirements.md)).

## Interfaces

- Its detections go to the Mission Controller, which reports targets and reads the exit sign.
- The Navigation Stack does not use detections directly. Standees reach Navigation as obstacles in the costmaps.

_Owner: please add the model, training data notes and the inference node._
