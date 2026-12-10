# Setup verification - 2026-11-29

- Python 3.12.10 project virtual environment created in `.venv`.
- Existing native ZED SDK: 5.6.0, `C:/Program Files (x86)/ZED SDK`.
- Installed PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Ultralytics 8.4.220, and SDK-matched pyzed 5.6.
- RTX 3070 (8192 MiB): CUDA detected and GPU matrix calculation passed.
- YOLO11 nano GPU inference passed with randomly initialized weights on a synthetic image. This verifies execution only, not detection quality.
- `pip check` passed. Exact installed packages are in `requirements-windows.lock.txt`.
- All starter Python files compiled successfully.
- Synthetic fixtures verified grouped train/validation placement, rejection of missing labels, and contact-sheet generation.
- Architecture SVG passed XML parsing; Mermaid source is in `docs/ARCHITECTURE.md`.
- Metadata inventory found 12 SVO clips, totaling 3,671,058,589 bytes, in two provisional session folders.
- OneDrive manifest read and staging a sample SVO both failed with `OSError: [Errno 22] Invalid argument`. No real frames were exported; all class coverage remains UNKNOWN.
- Initial direct SDK open reported INVALID SVO FILE and attempted automatic repair, reporting failure to replace the source file. This does not establish actual corruption: the source is not reliably readable through OneDrive. The exporter now copies the entire recording to temporary local storage before SDK access, keeping SDK repair away from originals.

Next action: make `standee_raw` fully local with Explorer's **Always keep on this device**, then confirm ZED Studio playback and rerun the sample export in README.md. If a fully local copy still fails, test a short nonsynced path and inspect compatibility/file integrity before any repair of the original.

No annotations, trained course model, real-data accuracy results, or robot integration have been produced yet. The ROS architecture and workflow are implementation drafts.
