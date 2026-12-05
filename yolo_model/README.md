# yolo_model

**Owner:** Koko

YOLO detection of the standee targets in the ZED 2 camera images. The reported class labels are `SAFE`, `INJURED`, `HOSTAGE` and `THREAT` (see [challenge requirements](../docs/challenge-requirements.md)).

**Status:** a first model (`v1_real`) is trained and evaluated offline, and the star colour reader works offline on the recordings. The ROS 2 inference node and map-frame localization are not built yet.

## Interfaces (contract, not yet implemented)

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

## Results: `v1_real` (real images only)

Validation on three squash-court clips (207 images) that were not trained on. Found and false-alarm counts use confidence 0.25 and IoU 0.5.

| Class | mAP50 | mAP50-95 | Found | False alarms |
| --- | --- | --- | --- | --- |
| SAFE | 0.93 | 0.69 | 49 / 54 | 12 |
| INJURED | 0.58 | 0.45 | 3 / 9 | 0 |
| HOSTAGE | 0.89 | 0.67 | 31 / 34 | 6 |
| THREAT | 0.92 | 0.73 | 28 / 32 | 10 |
| star | 0.79 | 0.50 | 22 / 40 | 2 |
| floor_square | 0.91 | 0.55 | 122 / 131 | 26 |
| **all** | **0.84** | **0.60** | | |

Plots: [results.png](results/v1_real/results.png), [confusion_matrix.png](results/v1_real/confusion_matrix.png).

Read these with care:

- All squash-court footage comes from one afternoon, so validation is likely optimistic. There is no independent test set yet.
- `INJURED` is weak: 92 training boxes, very few from the squash court. Misses are mostly reported as `THREAT` or `HOSTAGE`.
- Small, edge-on or blurred stars are often missed.
- Many `floor_square` boxes are loose.

## Star colour reader

[scripts/star_colour.py](scripts/star_colour.py) reads the exit star's colour from the YOLO `star` box. It uses only numpy and OpenCV, so the ROS 2 node can import it.

1. **One frame:** crop the box, trimming 15% off each side, then convert to HSV. Keep the saturated, bright "ink" pixels (S ≥ 60, V ≥ 60) and sort them by hue into red, yellow, green or blue. The winning colour must own at least 50% of the ink. Otherwise, or if the box is under 28 px tall or has too little ink, the result is `UNKNOWN`. Hue edges sit in the gaps between the measured colours ([hue_by_colour.png](reports/star_colour/hue_by_colour.png)). Orange/brown (hue 9–22) counts as no colour, because brown cardboard was once read as red.
2. **Over frames:** `StarVoter` decides once one colour has at least 5 readings within 3 s and at least 80% of the votes. If two colours each have 5 or more readings, it refuses to decide. It never changes its decision, because Navigation acts on the first `ExitClue`. The node must therefore read stars at roughly 2 Hz or faster.

`CONTRACT_CODE` maps the colour to `ExitClue.color` (`UNKNOWN` 0, `RED` 1, `BLUE` 2, `GREEN` 3, `YELLOW` 4).

**Answer key:** [configs/star_colours.csv](configs/star_colours.csv) holds the colour of each of the 345 labelled star boxes: YELLOW 150, BLUE 112, GREEN 49, RED 26, UNREADABLE 8. It was checked by eye from the review sheets made by `label_star_colours.py`. Three boxes in `20261202_1554_c030` that were not stars were removed from the labels ([removed_star_boxes.txt](reports/star_colour/removed_star_boxes.txt)). `dataset_v1` and `v1_real` still contain them, so rebuild before the next training run.

**Results** (`eval_star_colour.py`; thresholds tuned on train clips only):

| Test | Result |
| --- | --- |
| Labelled boxes, train (298 readable) | 277 correct, 21 `UNKNOWN`, **0 wrong colour** |
| Labelled boxes, val (39 readable: red, blue, yellow) | 34 correct, 5 `UNKNOWN`, **0 wrong colour** |
| Full chain (YOLO → reader → voter) on all 44 recordings, every 2nd frame | 12 of 14 clips with stars decided correctly, within 0.5–9.3 s; **0 wrong; 0 decisions on the 30 clips without stars** |

The two undecided clips:
- `20261124_1250_c004`: only distant, blurred stars, all `UNKNOWN`.
- `20261124_1250_c005`: blue and green stars in view at the same time, so the voter correctly refused to choose. The competition has only one star.

Limits:
- Green is tested on training footage only; val has no green star.
- All footage comes from two lighting setups. Recheck `hue_by_colour.png` at the venue.
- Requiring the star to sit inside a target-card box made no difference here, so the reader does not use that check.

```powershell
& $py scripts/eval_star_colour.py boxes            # per-box accuracy, hue plot (add --tune to re-search thresholds)
& $py scripts/eval_star_colour.py clips --every 2  # full chain on every recording in standee_raw/
```

## Training data

| | |
| --- | --- |
| Recordings | 43 ZED SVO clips, 1280 × 720 at 15 fps: office (24 Nov, 12 clips) and squash court (2 Dec, 31 clips) |
| Images | 2,711 exported (every 5th frame), 1,200 kept after near-duplicate removal, 1,196 labelled, 4 skipped as too blurry |
| Boxes | SAFE 503, INJURED 101, HOSTAGE 199, THREAT 307, star 345, floor_square 746 |
| Split | Whole clips ([configs/splits.csv](configs/splits.csv)): 989 train, 207 val (`20261202_1554_c002`, `c028`, `blue_exit_1`) |

Labelling rules: box the printed card (not the cardboard stand); a card with a star gets a card box and a `star` box; real people copying the poses get no box; an empty label file means "reviewed, nothing here". The `THREAT` card also shows a second person and gets a single `THREAT` box.

In git: labels (`data/labels/`), configs, scripts, selection reports and result plots. **Not in git:** recordings, images and weights (see [.gitignore](.gitignore)). Ask Koko for the recordings and `models/v1_real_best.pt`.

## Folder layout

| Path | Contents | In git |
| --- | --- | --- |
| `scripts/` | Export, frame selection, labelling helpers, dataset build, training, offline detection | Yes |
| `configs/` | Class list (`data.yaml`), clip-to-split assignment (`splits.csv`), star colour answer key (`star_colours.csv`) | Yes |
| `data/labels/` | Reviewed YOLO labels, one file per image | Yes |
| `reports/` | Export and frame-selection records, skipped images, star colour review sheets and results | Yes |
| `results/` | Plots and metrics of trained models | Yes |
| `standee_raw/` | Original ZED recordings (about 13 GB) | No |
| `data/frames_all/`, `data/dataset_v1/`, `data/cvat_upload/` | Exported images, built dataset, CVAT batches | No |
| `runs/`, `models/` | Full training runs and weights | No |
| `docs/course/`, `docs/archive/` | Course PDFs and early planning notes from before this repo | No |

## Reproduce (Windows, NVIDIA GPU)

Run from `yolo_model/`. Python 3.12, ZED SDK 5.x. Put the recordings in `standee_raw/<session>/*.svo`.

```powershell
.\scripts\setup_windows.ps1 -InstallZedApi
$py = ".\.venv\Scripts\python.exe"
& $py scripts/export_all.py --every 5                       # SVO -> data/frames_all/
& $py scripts/prepare_dataset.py --output data/dataset_v1   # labels + splits -> YOLO dataset
& $py scripts/train.py --data data/dataset_v1/data.yaml --name v1_real
```

`train.py` starts from `models/yolo11s.pt` (COCO weights from Ultralytics).

Offline check of the detector on a folder or a recording:

```powershell
& $py scripts/detect_pipeline.py --source data/frames_all/20261202_1554_c028 --weights models/v1_real_best.pt
& $py scripts/detect_pipeline.py --source standee_raw/20261202_1554/blue_exit_1.svo --depth --every 3
```

`--depth` reports camera-frame coordinates only, not `map`.

## Adding new recordings

1. `export_all.py` exports any new clips.
2. `select_frames.py` drops near-duplicates. It selects across every clip in `--frames`, so point it at a folder holding only the new clips and give it a new `--upload` and `--report`.
3. `prelabel.py` trains a helper model on the labelled images and pre-draws boxes for CVAT (format "Ultralytics YOLO Detection 1.0"). Pass the new selection with `--selected`.
4. Correct in CVAT, then `import_cvat.py <export.zip>`.
5. Add each new clip to `configs/splits.csv` (keep one new squash-court session as `test`), then build `dataset_v2`.

## Pipeline

```mermaid
flowchart LR
    A[ZED image] --> B[Letterbox] --> C[YOLO11s] --> D[Decode, per-class threshold,<br/>class-agnostic NMS] --> E[Un-letterbox]
    E --> F[Target cards] --> G[Depth + TF -> map x,y<br/>TODO] --> H[StandeeDetection<br/>TODO]
    E --> I[Star box] --> J[HSV colour read + StarVoter] --> K[ExitClue<br/>TODO]
```

## To do

Can start now:

- [x] Star colour reader and multi-frame voter (offline; see [Star colour reader](#star-colour-reader)).
- [ ] Ground-plane position: robust depth in the box, camera intrinsics, TF to `map` at the image capture time. Publish nothing if depth or TF is invalid.
- [ ] ROS 2 Humble node publishing both topics (Python 3.10), with a check against the shared contracts.
- [ ] Per-class confidence thresholds, and when to report `UNKNOWN`.

Needs new recordings or hardware:

- [ ] More squash-court footage, especially `INJURED` and distant stars; a separate test session.
- [ ] Synthetic training images from flat card photos; compare against `v1_real` on real validation.
- [ ] Try 960 input for small stars.
- [ ] Measure classification range (Mapping's `visibility.yolo_range_m`) and position error against taped ground truth (target: within 0.75 m).
- [ ] Export (TensorRT) and measure speed on the car's computer.
