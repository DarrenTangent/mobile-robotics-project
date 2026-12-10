# yolo_model

**Owner:** Koko

YOLO detection of the standee targets in the ZED 2 camera images. The reported class labels are `SAFE`, `INJURED`, `HOSTAGE` and `THREAT` (see [challenge requirements](../docs/challenge-requirements.md)).

**Status:** the current model (`v2_synth`, real + synthetic images) is trained and evaluated offline; the star and floor-square colour readers work offline on the recordings. The ROS 2 node ([yolo_perception/](yolo_perception/README.md)) publishes both contract topics and passes its tests on a laptop. It has not run on the car yet.

## Interfaces (implemented in [yolo_perception](yolo_perception/README.md), not yet run on the car)

- Publishes `perception/standee_detections` (`first_responder_interfaces/msg/StandeeDetection`) for the Mission Controller. Each detection includes the ground-plane position in `map`, the standee class, and the image capture timestamp.
- Publishes `perception/exit_clue` (`first_responder_interfaces/msg/ExitClue`) when perception reads the colored star. The message carries the color and capture time. The Mission Controller uses the color to select the exit.
- The Navigation Stack does not use detections directly. Standees reach Navigation as obstacles in the costmaps.

Both topics: reliable, volatile, keep last 10. See the [shared ROS 2 contracts](../first_responder_interfaces/README.md).

## Model

YOLO11s (9.4M parameters), fine-tuned from COCO weights, 640 input.

| Model ID | Class | In `StandeeDetection.target_class` |
| --- | --- | --- |
| 0 | `SAFE` | 1 |
| 1 | `INJURED` | 2 |
| 2 | `HOSTAGE` | 3 |
| 3 | `THREAT` | 4 |
| 4 | `star` | not a target; its colour feeds `ExitClue` |
| 5 | `floor_square` | not part of any contract |

For the four target classes, `target_class = model ID + 1` (0 is `UNKNOWN`).

## Results

Three models, all YOLO11s with the same recipe (100 epochs, batch 16, 640 input), scored on the same three squash-court val clips (207 images, labels after the fixes in [label_fixes.txt](reports/label_fixes.txt)). None of them was trained on these clips.

| Model | Trained on | mAP50 | mAP50-95 | Cards right class (of 129) | Stars found (of 40) | Designs check (of 535) |
| --- | --- | --- | --- | --- | --- | --- |
| `v1_real` | 989 real images, before the label fixes | 0.83 | 0.59 | 109 | 22 | 235 |
| `v2_real` | 989 real images | 0.88 | **0.64** | 113 | 21 | 240 |
| **`v2_synth`** | 989 real + 1,000 synthetic | **0.88** | 0.60 | **117** | **29** | 533 |

**Current model: `v2_synth`** (`models/v2_synth_best.pt`). It gets the most cards right and finds the most stars, which the exit depends on. `v2_real` draws slightly tighter boxes (higher mAP50-95), which matters less here than finding the right class. The designs check is the synthetic check set from [eval_designs.py](scripts/eval_designs.py) ([design_check.md](reports/design_check.md)): it flatters `v2_synth`, but it shows the real-only models almost never name the two `THREAT` designs that were never filmed (`Threat` 6/81 and `Threat 4` 10/94 for `v1_real`).

`v2_synth` per class (confidence 0.25, class-agnostic NMS, IoU 0.5; [scripts/count_val.py](scripts/count_val.py)):

| Class | mAP50 | mAP50-95 | Right | Wrong class | Missed | False alarms |
| --- | --- | --- | --- | --- | --- | --- |
| SAFE | 0.96 | 0.69 | 51 / 54 | 1 | 2 | 7 |
| INJURED | 0.83 | 0.56 | 6 / 10 | 0 | 4 | 0 |
| HOSTAGE | 0.93 | 0.68 | 31 / 33 | 1 | 1 | 3 |
| THREAT | 0.92 | 0.74 | 29 / 32 | 2 | 1 | 5 |
| star | 0.78 | 0.44 | 29 / 40 | 0 | 11 | 3 |
| floor_square | 0.89 | 0.52 | 119 / 131 | 0 | 12 | 26 |
| **all** | **0.88** | **0.60** | | | | |

Plots: [v2_synth](results/v2_synth/results.png) ([confusion matrix](results/v2_synth/confusion_matrix.png)), [v2_real](results/v2_real/results.png), [v1_real](results/v1_real/results.png).

Every false alarm and wrong class is in [v2_synth_val_mistakes.jpg](reports/v2_synth_val_mistakes.jpg) ([scripts/mistake_sheet.py](scripts/mistake_sheet.py)). Looking at them:

- Most `floor_square` false alarms are real exit sheets seen far away as thin strips at the base of the wall. They were not labelled, so the real false-alarm rate is much lower than 26.
- Several card false alarms are two cards leaning side by side, drawn as one box.
- The real mistakes to watch are `THREAT` on brown cardboard (0.54), on a small object (0.28) and on a person (0.25). A `THREAT` threshold around 0.6 (`--class-conf THREAT=0.6`) removes them; check it does not drop real threats on the test recording.

Read these with care:

- All squash-court footage comes from one afternoon, so validation is likely optimistic. There is no independent test set yet.
- `INJURED` has only 10 val boxes, so 6 / 10 against `v1_real`'s 2 / 10 is a direction, not a precise figure.
- Small, edge-on or blurred stars are still often missed.

## Star colour reader

[star_colour.py](yolo_perception/yolo_perception/star_colour.py) (in the ROS package; `scripts/star_colour.py` re-exports it) reads the exit star's colour from the YOLO `star` box. It uses only numpy and OpenCV, so the ROS 2 node can import it.

1. **One frame:** crop the box, trimming 15% off each side, then convert to HSV. Keep the saturated, bright "ink" pixels (S ≥ 60, V ≥ 60) and sort them by hue into red, yellow, green or blue. The winning colour must own at least 50% of the ink. Otherwise, or if the box is under 28 px tall or has too little ink, the result is `UNKNOWN`. Hue edges sit in the gaps between the measured colours ([hue_by_colour.png](reports/star_colour/hue_by_colour.png)). Orange/brown (hue 9–22) counts as no colour, because brown cardboard was once read as red.
2. **Over frames:** `StarVoter` decides once one colour has at least 5 readings within 3 s and at least 80% of the votes. If two colours each have 5 or more readings, it refuses to decide. It never changes its decision, because Navigation acts on the first `ExitClue`. The node must therefore read stars at roughly 2 Hz or faster.

`CONTRACT_CODE` maps the colour to `ExitClue.color` (`UNKNOWN` 0, `RED` 1, `BLUE` 2, `GREEN` 3, `YELLOW` 4).

**Answer key:** [configs/star_colours.csv](configs/star_colours.csv) holds the colour of each of the 345 labelled star boxes: YELLOW 150, BLUE 112, GREEN 49, RED 26, UNREADABLE 8. It was checked by eye from the review sheets made by `label_star_colours.py`. Three boxes in `20261202_1554_c030` that were not stars were removed from the labels ([removed_star_boxes.txt](reports/star_colour/removed_star_boxes.txt)). `dataset_v1` and `v1_real` still contain them; `dataset_v2_*` and the v2 models do not.

**Results** (`eval_star_colour.py`; thresholds tuned on train clips only):

| Test | Result |
| --- | --- |
| Labelled boxes, train (298 readable) | 277 correct, 21 `UNKNOWN`, **0 wrong colour** |
| Labelled boxes, val (39 readable: red, blue, yellow) | 34 correct, 5 `UNKNOWN`, **0 wrong colour** |
| Full chain (YOLO → reader → voter) on all 43 recordings, every 2nd frame | 12 of 14 clips with stars decided correctly, within 0.5–9.3 s; **0 wrong; 0 decisions on the 29 clips without stars**. Same with `v1_real` and `v2_synth` ([clips_result_v2_synth.csv](reports/star_colour/clips_result_v2_synth.csv)) |

The two undecided clips:
- `20261124_1250_c004`: only distant, blurred stars, all `UNKNOWN`.
- `20261124_1250_c005`: blue and green stars in view at the same time, so the voter correctly refused to choose. The competition has only one star.

Limits:
- Green is tested on training footage only; val has no green star.
- All footage comes from two lighting setups. Recheck `hue_by_colour.png` at the venue.
- Requiring the star to sit inside a target-card box made no difference here, so the reader does not use that check.

```powershell
& $py scripts/eval_star_colour.py boxes            # per-box accuracy, hue plot (add --tune to re-search thresholds)
& $py scripts/eval_star_colour.py clips --every 2  # full chain on every recording in standee_raw/ (default weights: models/v2_synth_best.pt)
```

## Floor square colour reader

The same reader ([star_colour.py](yolo_perception/yolo_perception/star_colour.py), preset `floor_square`) reads the colour of the corner sheets. It is meant for Mapping, which wants to know when an exit sheet of a given colour is ahead during premapping.

A floor box is mostly wooden floor (hue 11–24, saturation around 100) and wall, so this preset differs from the star one:
- the winning colour's share is taken over coloured pixels only, so wood does not dilute it;
- red ends at hue 11 and yellow starts at 26, leaving the wood band as no colour;
- red and yellow pixels need saturation of at least 110, because they sit next to wood in hue;
- blue needs at least 70, because the office carpet is bluish grey;
- red starts at hue 170, so faded purple-blue no longer wraps into red.

**Answer key:** [configs/floor_colours.csv](configs/floor_colours.csv) holds YELLOW 246, BLUE 243, RED 132, GREEN 102 and UNREADABLE 23 of the 746 labelled floor boxes. It was checked by eye from `label_star_colours.py --cls floor_square`.

| Labelled boxes (thresholds tuned on train only) | Correct | `UNKNOWN` | Wrong colour |
| --- | --- | --- | --- |
| Train (594 readable) | 499 | 95 | **0** |
| Val (129 readable) | 103 | 26 | **0** |

Distant sheets seen as thin, faded strips are the usual `UNKNOWN`. The squash court's red floor lines are not sheets: `floor_square` boxes near them can still be wrong, so test the full YOLO → reader chain on a recording before relying on it.

**Published by the node:** `perception/sheet_detections` (colour and `odom` position, for Mapping; agreed with Kiran, `SheetDetection` added in a contracts PR) and `sensor/landmark_observations` (range and bearing from `base_link`, for Localisation). See [yolo_perception/README.md](yolo_perception/README.md#floor-sheets-corner-exits).

```powershell
& $py scripts/eval_star_colour.py --cls floor_square boxes   # add --tune to re-search thresholds
```

## Synthetic training images

[scripts/make_synthetic.py](scripts/make_synthetic.py) pastes the 15 printed card designs (in `data/target_images/`, not in git) onto real **train** frames. The frames keep their reviewed labels, and a new card never overlaps a labelled box. Card size and position are sampled from the real labelled cards. Each card is turned 0–65° away from the camera, leaned a few degrees, and given lower contrast, the room's colour cast, blur or motion blur, noise and JPEG compression. Card and star boxes come from the geometry.

Designs that never appear in the recordings are picked more often: `Threat 4` and the greyscale `Threat`. So are both `Injured` designs. `synthetic_v1` is 1,000 images with 1,746 cards.

Val and test stay real: `prepare_dataset.py --extra-train` adds synthetic images to train only.

```powershell
& $py scripts/make_synthetic.py --n 1000 --out data/synthetic_v1
& $py scripts/prepare_dataset.py --output data/dataset_v2_synth --extra-train data/synthetic_v1
```

[eval_designs.py](scripts/eval_designs.py) scores each design on a synthetic check set built on val-clip backgrounds, which is never trained on. It shows whether a design is detected at all, but it flatters models trained on synthetic images, so it is not a real accuracy figure.

## Training data

| | |
| --- | --- |
| Recordings | 43 ZED SVO clips, 1280 × 720 at 15 fps: office (24 Nov, 12 clips) and squash court (2 Dec, 31 clips) |
| Images | 2,711 exported (every 5th frame), 1,200 kept after near-duplicate removal, 1,196 labelled, 4 skipped as too blurry |
| Boxes | SAFE 503, INJURED 103, HOSTAGE 196, THREAT 303, star 345, floor_square 746 (after the fixes in [label_fixes.txt](reports/label_fixes.txt)) |
| Synthetic | 1,000 images in train only ([Synthetic training images](#synthetic-training-images)) |
| Split | Whole clips ([configs/splits.csv](configs/splits.csv)): 989 train, 207 val (`20261202_1554_c002`, `c028`, `blue_exit_1`) |

Labelling rules: box the printed card (not the cardboard stand); a card with a star gets a card box and a `star` box; real people copying the poses get no box; an empty label file means "reviewed, nothing here". The `THREAT` card also shows a second person and gets a single `THREAT` box.

In git: labels (`data/labels/`), configs, scripts, selection reports and result plots. **Not in git:** recordings, images and weights (see [.gitignore](.gitignore)). Ask Koko for the recordings and `models/v2_synth_best.pt`.

## Folder layout

| Path | Contents | In git |
| --- | --- | --- |
| `yolo_perception/` | ROS 2 package: the perception node, the judges' target-file writer (`report_node`), their plain-Python cores and tests ([README](yolo_perception/README.md)) | Yes |
| `scripts/` | Export, frame selection, labelling helpers, dataset build, training, offline detection and checks | Yes |
| `configs/` | Class list (`data.yaml`), clip-to-split assignment (`splits.csv`), star and floor colour answer keys | Yes |
| `data/labels/` | Reviewed YOLO labels, one file per image | Yes |
| `reports/` | Export and frame-selection records, skipped images, star colour review sheets and results | Yes |
| `results/` | Plots and metrics of trained models | Yes |
| `standee_raw/` | Original ZED recordings (about 13 GB) | No |
| `data/frames_all/`, `data/dataset_*/`, `data/cvat_upload/`, `data/synthetic_*/`, `data/target_images/` | Exported images, built datasets, CVAT batches, synthetic images, card originals | No |
| `runs/`, `models/` | Full training runs and weights | No |
| `docs/course/`, `docs/archive/` | Course PDFs and early planning notes from before this repo | No |

## Reproduce (Windows, NVIDIA GPU)

Run from `yolo_model/`. Python 3.12, ZED SDK 5.x. Put the recordings in `standee_raw/<session>/*.svo`.

```powershell
.\scripts\setup_windows.ps1 -InstallZedApi
$py = ".\.venv\Scripts\python.exe"
& $py scripts/export_all.py --every 5                       # SVO -> data/frames_all/
& $py scripts/make_synthetic.py --n 1000 --out data/synthetic_v1                                # needs data/target_images/
& $py scripts/prepare_dataset.py --output data/dataset_v2_synth --extra-train data/synthetic_v1   # labels + splits -> YOLO dataset
& $py scripts/train.py --data data/dataset_v2_synth/data.yaml --name v2_synth
```

`train.py` starts from `models/yolo11s.pt` (COCO weights from Ultralytics).

Offline check of the detector on a folder or a recording:

```powershell
& $py scripts/detect_pipeline.py --source data/frames_all/20261202_1554_c028 --weights models/v2_synth_best.pt
& $py scripts/detect_pipeline.py --source standee_raw/20261202_1554/blue_exit_1.svo --depth --every 3
```

`--depth` reports camera-frame coordinates only, not `map`.

## Adding new recordings

1. `export_all.py` exports any new clips.
2. `select_frames.py` drops near-duplicates. It selects across every clip in `--frames`, so point it at a folder holding only the new clips and give it a new `--upload` and `--report`.
3. `prelabel.py` trains a helper model on the labelled images and pre-draws boxes for CVAT (format "Ultralytics YOLO Detection 1.0"). Pass the new selection with `--selected`.
4. Correct in CVAT, then `import_cvat.py <export.zip>`.
5. Add each new clip to `configs/splits.csv` (keep one new squash-court session as `test`), then build a new dataset folder (e.g. `dataset_v3_synth`) and retrain.

## Pipeline

```mermaid
flowchart LR
    A[ZED image] --> B[Letterbox] --> C[YOLO11s] --> D[Decode, per-class threshold,<br/>class-agnostic NMS] --> E[Un-letterbox]
    E --> F[Target cards] --> G[Depth in box + TF -> map x,y] --> H[StandeeDetection]
    E --> I[Star box] --> J[HSV colour read + StarVoter<br/>reset per run] --> K[ExitClue, once per run]
```

## To do

Can start now:

- [x] Star colour reader and multi-frame voter (offline; see [Star colour reader](#star-colour-reader)).
- [x] Ground-plane position: robust depth in the box, camera intrinsics, TF to `map` at the image capture time. Publish nothing if depth or TF is invalid.
- [x] ROS 2 node publishing both topics (Python 3.8 for Foxy on the Jetson), tested on Jazzy with fake camera topics ([yolo_perception](yolo_perception/README.md)).
- [x] Per-class confidence thresholds (`THREAT=0.6`, others 0.5); below them a card is published as `UNKNOWN`.
- [x] Judges' target file (`CLASS, x_cm, y_cm`, at most 12 lines, red-corner frame) written on the car by `report_node` ([details](yolo_perception/README.md#target-report-the-judges-file)).
- [ ] Agree the `map` origin with the team and set the report's frame change to match.
- [ ] Run the node on the Jetson: ZED topic names, speed (TensorRT export if needed), TF from Localisation and the camera mount.
- [ ] Add a contract test with the real node to `first_responder_interfaces/test` (contracts PR).
- [ ] Label the distant floor sheets in val, so `floor_square` false alarms are measured properly.
- [x] Floor square colour reader, now in the node: `perception/sheet_detections` for Mapping (contract agreed with Kiran; `SheetDetection` added in a contracts PR) and `sensor/landmark_observations` for Localisation's EKF.

Needs new recordings or hardware:

- [ ] More squash-court footage, especially `INJURED` and distant stars; a separate test session. (Dec 8 `INJURED` videos imported with `scripts/import_videos.py`: 548 frames with first-guess labels, to be checked.)
- [x] Synthetic training images from the card originals (see [Synthetic training images](#synthetic-training-images)).
- [ ] Try 960 input for small stars.
- [ ] Measure classification range (Mapping's `visibility.yolo_range_m`) and position error against taped ground truth (target: within 0.75 m).
- [ ] Export (TensorRT) and measure speed on the car's computer.
