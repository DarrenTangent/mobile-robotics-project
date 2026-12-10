# yolo_perception

**Owner:** Koko

ROS 2 node that runs the YOLO model on the ZED 2 camera. It publishes where each standee is on the map, the exit colour read from the star, and the coloured floor sheets (corner exits): for Mapping during premapping, and as landmarks for Localisation.

**Status:** built and tested on a laptop (ROS 2 Jazzy in WSL, plus real ZED recordings without ROS). **Not yet run on the car** (ROS 2 Foxy on the Jetson), with the real ZED wrapper or with real localisation.

## What it publishes

| Topic | Type | When | Content |
| --- | --- | --- | --- |
| `perception/standee_detections` | `first_responder_interfaces/StandeeDetection` | Every processed frame, one message per card seen | `header.stamp` = image capture time, `header.frame_id` = `map`, `x`, `y` in metres, `target_class` |
| `perception/exit_clue` | `first_responder_interfaces/ExitClue` | **Once per run**, when the star colour is decided | `stamp` = capture time of the deciding frame, `color` (RED 1, BLUE 2, GREEN 3, YELLOW 4) |
| `perception/sheet_detections` | `first_responder_interfaces/SheetDetection` (in the contracts PR) | Every processed frame, one message per sheet colour seen | `header.stamp` = capture time, `header.frame_id` = `odom`, `x`, `y` in metres, `color` (1–4 as ExitClue), `confidence` |
| `sensor/landmark_observations` | `std_msgs/Float32MultiArray` | Every processed frame in which a sheet is seen | Flat `[id, range_m, bearing_rad, ...]` from `base_link`, bearing positive to the left, `id` = sheet colour 1–4. This is the format Localisation's EKF already reads |
| `perception/debug_image` | `sensor_msgs/Image` | Only with `debug_image:=true` | Camera image with boxes, class, confidence and range, for `rqt_image_view` |

The contract topics are reliable, volatile, keep last 10, as in the [shared contracts](../../first_responder_interfaces/README.md). The landmark topic keeps the last 5 and works with Localisation's best-effort subscriber.

A second node in this package, `report_node`, writes **the judges' target file** (see [Target report](#target-report-the-judges-file)).

### Floor sheets (corner exits)

Each `floor_square` box with confidence at least 0.5 goes through the same steps:

1. Read its colour with the floor preset of the colour reader. If the colour can't be read, the box is not reported.
2. Take the median depth in its centre and turn it into a 3D point in the camera frame.
3. Turn that point into:
   - **for Mapping:** x, y in `odom` (`sheet_frame`), since the map does not exist while premapping;
   - **for Localisation:** range and bearing from `base_link` (`base_frame`), the measurement its EKF uses to correct the car's position against the four known sheet positions.

Each output is skipped on its own when its transform is missing, so one missing TF link does not block the other. Each colour is reported once per frame (the most confident box), and nothing beyond 3 m (`sheet_max_range_m`) is reported.

The exit colour still comes **only** from the star (`perception/exit_clue`). A sheet detection says where a corner square is, not which one is the exit.

### Standee detections

For each target card box in a frame:

1. Take the median ZED depth in the central half of the box. The edges are skipped because the wall or floor behind the card shows there.
2. Turn the box centre and that depth into a 3D point in the camera frame, using the camera's intrinsics.
3. Transform it into `map` with TF **at the image capture time**, and publish `x`, `y`.

The class is the model's class (`SAFE` 1, `INJURED` 2, `HOSTAGE` 3, `THREAT` 4) when its confidence is at least 0.5. `THREAT` needs 0.6, because in validation the model's low-confidence `THREAT` boxes were brown cardboard or a person. Below the threshold the card is still published, as `UNKNOWN` (0): the contract allows it to update a track, and the controller needs a valid class before reporting it.

A card is **not** published at all if any of these hold, so there is never a guessed position:
- there is no depth image, no camera info, or no `map` transform at that time;
- under 30% of the central area has valid depth (for example closer than about 0.5 m, or too blurred);
- it is more than 3 m away (`max_range_m`, the same as Mapping's `yolo_range_m`; recheck on the test recording).

The same card is published again in every frame where it is seen. Merging repeated sightings into one standee is the controller's job (contract: "repeated sightings are allowed").

### Exit clue

1. Each `star` box is read in colour: the saturated pixels' hue gives RED, YELLOW, GREEN, BLUE or UNKNOWN.
2. The votes are counted: the colour is decided when one colour has at least 5 readings within 3 s, and at least 80% of them agree. Two colours seen at once means no decision.
3. The decision is published once and never changed, because Navigation lifts the exit keep-out on the first clue.

The star needs no depth and no localisation, so the clue works even if TF is missing.

Before each run the vote must start empty, otherwise a star seen during a previous run or premapping would be lost: Mission Control ignores clues captured before its last reset. The node does this by subscribing to `mission/status` (Mission Control's `MissionStatus`): a new `run_id` clears the vote, and no star is read while the state is `PREMAPPING`.

## Target report (the judges' file)

The judges read one file from the car after the run ([scoring rules](../../docs/scoring-transcription.txt), section 3.4). `report_node` writes it from `perception/standee_detections`:

```
INJURED, 24, 37
HOSTAGE, 410, 655
```

One line per target: `CLASS, x, y`. Positions are whole centimetres in the **judges' frame**:
- origin (0, 0) at the red corner, where the mat corner meets the two walls;
- +x along the short edge (yellow corner at 638, 0);
- +y along the long edge (green corner at 0, 972; blue at 638, 972).

How the lines are made:
1. **Group:** each sighting joins the nearest target within 0.5 m (`merge_radius_m`), otherwise it starts a new one. A target's position is the median of its sightings. Targets that drift within 0.5 m of each other are merged, because two lines for one target can be voided.
2. **Class:** the most common known class among its sightings. `UNKNOWN` sightings help the position but do not vote. A target needs at least 3 known-class sightings (`min_votes`). Targets only ever seen as `UNKNOWN` are left out, unless `unknown_as` names a class for them.
3. **Order:** only the first 12 lines count, so the best-supported targets come first.
4. **Frame change:** `map` metres → judges' cm, using `origin_x_m`, `origin_y_m`, `yaw_deg` and `flip_y`. Positions slightly off the court are moved onto its edge; positions more than 50 cm off it are dropped.

When it writes:
- every 5 s while the list changes;
- at once when the mission state becomes `STOPPED` or `FINISHED`;
- when asked: `ros2 service call /perception/write_report std_srvs/srv/Trigger` (the reply lists the lines).

Every write is whole (temporary file, then rename), so a crash never leaves half a file. Sightings count only while the state is `RUNNING` or `STOPPING`. A new `run_id` starts an empty list, and the previous run's file is kept as `targets.run<N>.csv`.

The file goes to `~/sar_report/targets.csv` (`report_path`). It is started by the launch file; `report:=false` turns it off.

> **Team decision needed: where is the map origin?** The defaults assume `map` is the judges' frame in metres: origin at the red corner, +x along the short edge. Mapping's README currently puts the map origin at the start-sheet centre instead. Whichever is chosen, set `origin_x_m`, `origin_y_m` and `yaw_deg` in [config/perception.yaml](config/perception.yaml) to match. The zone positions in Navigation and Mission Control use the same `map` frame.

## What it needs from the rest of the car

| From | What | Notes |
| --- | --- | --- |
| ZED wrapper | Left colour image, depth registered to it (32FC1 metres), camera info | Default names `/zed/zed_node/rgb/image_rect_color`, `/zed/zed_node/depth/depth_registered`, `/zed/zed_node/rgb/camera_info`. **Check them on the car** with `ros2 topic list` and set them in [config/perception.yaml](config/perception.yaml). Colour and depth must carry the same stamps (they do in the ZED wrapper). |
| Localisation (Maryse) | TF `map → odom → base_link` | Looked up at the image capture time, with a 0.1 s wait. Standees need `map`, sheets for Mapping need `odom`, landmarks for Localisation need `base_link`. Her EKF already broadcasts `map → odom` (`tf_mode: map_to_odom`). |
| Whoever owns the robot description | TF `base_link → zed_camera_link` (camera mounting position) | The ZED wrapper publishes its own frames below `zed_camera_link`. **Owner to be agreed.** Without this transform no standee is published. |
| Mission Control (Ryan) | `mission/status` with `run_id` and `state` | Optional. Resets the star vote per run; tells `report_node` when sightings count and when the run is over. |

## Build and run

Run from the repository root:

```bash
source /opt/ros/foxy/setup.bash         # humble on the laptop
colcon build --packages-select first_responder_interfaces yolo_perception
source install/setup.bash
ros2 launch yolo_perception perception.launch.py weights:=/absolute/path/v2_synth_best.pt
# optional: namespace:=<robot namespace>  debug_image:=true
```

### On the Jetson: no PyTorch needed

The node picks how to run the model from the weights file:

| File | Runs with | Install on the Jetson |
| --- | --- | --- |
| `.engine` | TensorRT, on the GPU | **Nothing**: TensorRT, CUDA, numpy and OpenCV come with JetPack |
| `.onnx` | onnxruntime if installed, otherwise OpenCV (CPU, slow) | Nothing (or `onnxruntime-gpu` for speed) |
| `.pt` | Ultralytics + PyTorch | About 2–3 GB (`ultralytics` and NVIDIA's PyTorch wheel) |

Use the `.engine`. Steps:

1. Get `v2_synth_best.onnx` from Koko (not in git; made with [../scripts/export_onnx.py](../scripts/export_onnx.py)) and copy it to the Jetson.
2. Build the engine **on the Jetson**, since an engine only runs on the GPU and TensorRT version it was built with. This takes a few minutes and writes one file of about 20 MB:
   ```bash
   /usr/src/tensorrt/bin/trtexec --onnx=v2_synth_best.onnx --saveEngine=v2_synth_best.engine --fp16
   ```
3. Launch with it:
   ```bash
   ros2 launch yolo_perception perception.launch.py weights:=/absolute/path/v2_synth_best.engine
   ```
   The first log line says which backend loaded, for example `Loaded ... with tensorrt 8.5.2.2`.

If the engine will not load, run the `.onnx` directly (`weights:=/absolute/path/v2_synth_best.onnx`). It works with no install, but slowly, on the CPU.

On the laptop, Python needs `numpy`, `opencv` and `ultralytics` (`pip install ultralytics`) for the `.pt`.

All parameters, with notes, are in [config/perception.yaml](config/perception.yaml). Lines marked `[TUNE]` are set from the test recording, and `[CHECK]` lines on the car.

Every 10 s the node logs one health line, for example:

```
[yolo_perception]: 150 frames, 45 ms each | exit: RED | {'standees published': 212, 'star readings': 40, 'bad depth': 9, 'too far': 3}
```

If `no transform` keeps growing, the `map`, `base_link` or camera TF is missing. If the log says `No frames yet`, the image or depth topic name is wrong, or their stamps do not match.

## Code

The design rule matches the mapping package: only the two `*_node.py` files import `rclpy`, and everything else is plain Python, testable without ROS. The code targets Python 3.8 (Foxy on the Jetson).

| File | Does |
| --- | --- |
| [perception_node.py](yolo_perception/perception_node.py) | ROS plumbing: subscriptions, TF lookup, publishing, health log |
| [core.py](yolo_perception/core.py) | One frame in, contract-ready results out: class thresholds, depth, map position, star vote, the "never guess" rules |
| [detector.py](yolo_perception/detector.py) | The YOLO model with class-agnostic NMS: TensorRT `.engine` or `.onnx` with only numpy and OpenCV, or `.pt` with Ultralytics |
| [geometry.py](yolo_perception/geometry.py) | Depth in a box, pinhole model, quaternion → transform |
| [star_colour.py](yolo_perception/star_colour.py) | Star and floor-sheet colour reader, and the vote |
| [image_conv.py](yolo_perception/image_conv.py) | `sensor_msgs/Image` ↔ numpy without `cv_bridge`, and the debug overlay |
| [report_node.py](yolo_perception/report_node.py) | ROS plumbing for the judges' file: subscriptions, write timer, Trigger service |
| [report.py](yolo_perception/report.py) | Sightings → at most 12 `CLASS, x_cm, y_cm` lines: grouping, class vote, order, frame change, atomic write |

`perception/sheet_detections` needs `SheetDetection` in `first_responder_interfaces`, which is agreed with Kiran and added in a contracts PR. Until that is merged, the node logs a warning and still sends landmarks to Localisation.

## Tests

```bash
# from the repository root, after the build above
cd yolo_model/yolo_perception && python3 -m pytest test -q
```

The suite has 50 tests, all passing on ROS 2 Jazzy (Ubuntu 24.04, WSL), against the latest `main` contracts plus the proposed `SheetDetection`. Without that message, the sheet test is skipped.

| Test | Checks |
| --- | --- |
| `test_geometry.py` | Depth median ignores edges, NaN, inf and too-close values; the pinhole model; quaternions, including the camera optical frame |
| `test_core.py` | A card at a known pixel and depth lands at the right `map` x, y; class thresholds; every "do not publish" case; depth at lower resolution; star decided exactly once, on the 5th reading; reset per run; floor sheet colour, `odom` position, landmark range and bearing, one per colour, and the cases where a sheet is not reported |
| `test_detector.py` | The torch-free path: letterbox, decoding raw model output back to image pixels, class-agnostic NMS |
| `test_report.py` | Judges' format in whole cm; sightings merge and vote; separate targets stay separate; too few votes and `UNKNOWN`-only left out; at most 12, best first; offset, rotation and flip; off-court clamp or drop; whole-file write |
| `test_report_ros.py` | `report_node` on a ROS graph: premapping sightings ignored, file written on `FINISHED`, the Trigger service, and a new run archiving the old file |
| `test_image_conv.py` | ZED `bgra8` with row padding, `rgb8`, depth `32FC1` and `16UC1` |
| `test_node_ros.py` | The real node on a ROS graph, with a stand-in detector and fake ZED topics plus a static TF. It uses a static TF chain `map → odom → base_link → camera`. Checks that `StandeeDetection` arrives in `map` at the right x, y, that a 0.4 `THREAT` arrives as `UNKNOWN`, that one `ExitClue` RED arrives with its capture stamp even after more frames, that the landmark message is `[2, range, bearing]` for a blue sheet, and that `SheetDetection` arrives in `odom` at the right x, y. Skipped without ROS. |

[../scripts/check_node_on_svo.py](../scripts/check_node_on_svo.py) runs the same detector and core on recorded ZED clips, with real depth but no ROS. Positions are given relative to the camera, since recordings have no localisation. Results with `v2_synth` on four squash-court clips:
- The exit was decided correctly within 0.5 s in all 3 clips with a star (RED, BLUE, RED), and there was no decision in the clip without one.
- Cards were placed 0.5–5 m ahead, as filmed.
- In two clips all four sheet colours were seen at 1–6 m, each at a consistent bearing. This fits a 6.4 × 9.7 m court; accuracy is not measured yet. With the 3 m limit only the nearer sightings are sent: most sheets were seen at 3.5–4.5 m.
- Frames took about 45 ms on an RTX 3070.

## Not done yet

- Run on the Jetson: speed with Foxy, a TensorRT export if it is too slow, and the ZED topic names.
- Measure position error against taped positions, and set `max_range_m` (Mapping's `yolo_range_m`) from the test recording.
- Merge the contracts PR that adds `SheetDetection` and documents the landmark topic.
- Check on the car that red court lines are never reported as a RED sheet (use `debug_image:=true`). Localisation's EKF gate would reject an outlier, but Mapping's average would not. Offline check on saved frames: [../scripts/sheet_colour_check.py](../scripts/sheet_colour_check.py).
- Agree the map origin with the team and set the report's frame change (see [Target report](#target-report-the-judges-file)); then check one line of the file against a taped position.
- A contract test with this real node in `first_responder_interfaces/test` (the shared README asks each provider for one).
