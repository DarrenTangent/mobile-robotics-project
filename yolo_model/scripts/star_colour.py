"""The star / floor-square colour reader lives in the ROS package:
    yolo_perception/yolo_perception/star_colour.py

This file only re-exports it, so the offline scripts here (eval_star_colour.py,
label_star_colours.py) keep working with `from star_colour import ...`. Edit the package copy.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'yolo_perception'))

from yolo_perception.star_colour import (  # noqa: E402,F401
    COLOURS, CONTRACT_CODE, PRESETS, UNKNOWN, ReaderParams, StarReading, StarVoter,
    colour_of_hue, read_star_colour, read_star_in_frame, trimmed_crop)
