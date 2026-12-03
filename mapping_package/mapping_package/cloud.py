# Copyright 2026 Kiran
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Point cloud filtering and corner sheet colour detection, on plain arrays.

One call, ``process_cloud``, turns one camera frame into the two things the
premap builder needs:

    * obstacle points: hits at obstacle height, to mark cells as occupied;
    * sheet points: floor-level points whose colour matches a corner sheet,
      grouped by colour (red, blue, green, yellow).

Pure numpy, no ROS and no OpenCV. Reading the ``PointCloud2`` message and
unpacking its packed ``rgb`` field into separate red, green and blue bytes is
the node's job, so nothing here depends on the camera's message layout.

Frame assumption (the node must supply points in this frame)
    A camera-level frame: origin at the camera, x forward, y left, z up, with
    no tilt. Height above the floor is then ``z + camera_height_m``. Camera
    tilt is not in mapping.yaml, so a tilted camera would shift every height.

Ranges are straight-line distances from the camera. Output x, y values stay
in the input frame; the node moves them into odom with ``Rigid2D.apply``.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from mapping_package.config import COLOURS, CloudConfig, HsvRanges

__all__ = [
    'AMBIGUOUS',
    'NO_COLOUR',
    'CloudResult',
    'CloudStats',
    'classify_sheet_colours',
    'process_cloud',
    'rgb_to_hsv',
]

# Labels returned by classify_sheet_colours besides the indices of COLOURS.
NO_COLOUR = -1    # the pixel is in no colour box
AMBIGUOUS = -2    # the pixel is in the boxes of more than one colour


@dataclasses.dataclass(frozen=True)
class CloudStats:
    """
    Counts from one ``process_cloud`` call, for the status log.

    Fields
        n_input:     points in the cloud as given.
        n_used:      points left after stride, finite check and range limits.
        n_obstacle:  points in the obstacle height band.
        n_floor:     points low and near enough to be sheet candidates.
        n_ambiguous: floor points that matched more than one colour (dropped).
        sheet_counts: floor points kept for each colour, keyed by colour name.
    """

    n_input: int
    n_used: int
    n_obstacle: int
    n_floor: int
    n_ambiguous: int
    sheet_counts: dict[str, int]


@dataclasses.dataclass(frozen=True)
class CloudResult:
    """
    The output of ``process_cloud``.

    Fields
        obstacle_xy: array (M, 2), x and y of obstacle-height points.
        sheet_xy:    dict colour name -> array (K, 2). All four colours are
                     always present; a colour that was not seen is empty.
        stats:       a ``CloudStats`` with the counts.
    """

    obstacle_xy: np.ndarray
    sheet_xy: dict[str, np.ndarray]
    stats: CloudStats


# ---------------------------------------------------------------- colour

def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """
    Convert 8-bit RGB pixels to HSV on OpenCV's 8-bit scale.

    Inputs:  uint8 array (N, 3) of red, green, blue.
    Outputs: uint8 array (N, 3) of hue 0 to 179, saturation 0 to 255, value
             0 to 255, matching ``cv2.cvtColor(..., COLOR_RGB2HSV)`` to within
             one unit (see the test). Grey pixels get hue 0.
    Errors:  ValueError if the array is not uint8 with shape (N, 3).
    """
    rgb = _as_rgb(rgb)
    f = rgb.astype(np.float64)
    r, g, b = f[:, 0], f[:, 1], f[:, 2]
    top = f.max(axis=1)          # the value channel
    delta = top - f.min(axis=1)  # the spread between brightest and dimmest

    # Saturation: spread as a fraction of the value. Black has no spread.
    with np.errstate(divide='ignore', invalid='ignore'):
        sat = np.where(top > 0, 255.0 * delta / top, 0.0)

        # Hue in degrees: which channel is brightest decides the sector.
        hue = np.zeros_like(top)
        red_top = (delta > 0) & (top == r)
        green_top = (delta > 0) & (top == g) & ~red_top
        blue_top = (delta > 0) & ~red_top & ~green_top
        hue[red_top] = 60.0 * (g[red_top] - b[red_top]) / delta[red_top]
        hue[green_top] = 120.0 + 60.0 * (b[green_top] - r[green_top]) / delta[green_top]
        hue[blue_top] = 240.0 + 60.0 * (r[blue_top] - g[blue_top]) / delta[blue_top]
    hue = np.mod(hue, 360.0)

    # OpenCV stores hue as degrees / 2 so it fits in 0..179.
    out = np.empty((rgb.shape[0], 3), dtype=np.uint8)
    out[:, 0] = np.mod(np.rint(hue / 2.0), 180.0).astype(np.uint8)
    out[:, 1] = np.rint(sat).astype(np.uint8)
    out[:, 2] = top.astype(np.uint8)
    return out


def classify_sheet_colours(rgb: np.ndarray, sheet_hsv: HsvRanges) -> np.ndarray:
    """
    Label each pixel with the corner sheet colour it matches, if any.

    Inputs:  rgb: uint8 array (N, 3). sheet_hsv: the ``cloud.sheet_hsv``
             section of mapping.yaml (one or more HSV boxes per colour; the
             edges of a box count as inside).
    Outputs: int8 array (N,). The index into ``COLOURS`` (red 0, blue 1,
             green 2, yellow 3), ``NO_COLOUR`` for no match, or ``AMBIGUOUS``
             when the pixel is inside the boxes of more than one colour.
    Errors:  ValueError if rgb is not uint8 with shape (N, 3).
    """
    hsv = rgb_to_hsv(rgb).astype(np.int16)

    # One boolean column per colour: is the pixel in any of that colour's boxes?
    matches = np.zeros((hsv.shape[0], len(COLOURS)), dtype=bool)
    for index, colour in enumerate(COLOURS):
        for box in sheet_hsv.for_colour(colour):
            low = np.array(box[:3], dtype=np.int16)
            high = np.array(box[3:], dtype=np.int16)
            matches[:, index] |= ((hsv >= low) & (hsv <= high)).all(axis=1)

    labels = np.full(hsv.shape[0], NO_COLOUR, dtype=np.int8)
    count = matches.sum(axis=1)
    single = count == 1
    labels[single] = matches[single].argmax(axis=1).astype(np.int8)
    labels[count > 1] = AMBIGUOUS
    return labels


# ---------------------------------------------------------------- the cloud

def process_cloud(
    xyz: np.ndarray,
    rgb: np.ndarray,
    cloud: CloudConfig,
    camera_height_m: float,
) -> CloudResult:
    """
    Filter one camera frame and split it into obstacle and sheet points.

    Inputs
        xyz: float array (N, 3) in the camera-level frame (see module note).
        rgb: uint8 array (N, 3), the colour of each point, same order as xyz.
        cloud: the ``cloud`` section of mapping.yaml.
        camera_height_m: ``robot.camera_height_m``, metres above the floor.
    Outputs
        A ``CloudResult``. Neither input array is changed.
    Errors
        ValueError if the arrays have the wrong shape or type, or the camera
        height is not a positive finite number.

    Steps, in order
        1. keep every ``stride``-th point;
        2. drop points that are NaN or infinite;
        3. drop points closer than ``min_range_m`` or farther than ``max_range_m``;
        4. height above floor = z + camera_height_m;
        5. obstacle points: height between ``obstacle_z_min_m`` and ``obstacle_z_max_m``;
        6. floor points: height at most ``sheet_z_max_m`` and range at most
           ``sheet_max_range_m``. There is no lower height limit, so points
           below the floor are kept; only a colour match makes one a sheet point;
        7. colour the floor points and group them; ambiguous ones are dropped.
    """
    xyz = _as_xyz(xyz)
    rgb = _as_rgb(rgb)
    if xyz.shape[0] != rgb.shape[0]:
        raise ValueError(
            f'xyz has {xyz.shape[0]} points but rgb has {rgb.shape[0]}')
    camera_height_m = float(camera_height_m)
    if not np.isfinite(camera_height_m) or camera_height_m <= 0.0:
        raise ValueError(f'camera_height_m must be positive, got {camera_height_m}')
    n_input = int(xyz.shape[0])

    # Steps 1 to 3: thin out, then drop bad and out-of-range points.
    xyz = xyz[::cloud.stride]
    rgb = rgb[::cloud.stride]
    finite = np.isfinite(xyz).all(axis=1)
    xyz, rgb = xyz[finite], rgb[finite]
    dist = np.linalg.norm(xyz, axis=1)
    in_range = (dist >= cloud.min_range_m) & (dist <= cloud.max_range_m)
    xyz, rgb, dist = xyz[in_range], rgb[in_range], dist[in_range]

    # Steps 4 to 6: sort the remaining points by height.
    height = xyz[:, 2] + camera_height_m
    obstacle = (height >= cloud.obstacle_z_min_m) & (height <= cloud.obstacle_z_max_m)
    floor = (height <= cloud.sheet_z_max_m) & (dist <= cloud.sheet_max_range_m)

    # Step 7: colour only the floor points, since only they can be sheets.
    floor_xy = xyz[floor][:, :2]
    labels = classify_sheet_colours(rgb[floor], cloud.sheet_hsv)
    sheet_xy = {
        colour: floor_xy[labels == index] for index, colour in enumerate(COLOURS)
    }

    stats = CloudStats(
        n_input=n_input,
        n_used=int(xyz.shape[0]),
        n_obstacle=int(obstacle.sum()),
        n_floor=int(floor.sum()),
        n_ambiguous=int((labels == AMBIGUOUS).sum()),
        sheet_counts={c: int(p.shape[0]) for c, p in sheet_xy.items()},
    )
    return CloudResult(
        obstacle_xy=xyz[obstacle][:, :2], sheet_xy=sheet_xy, stats=stats)


# ---------------------------------------------------------------- internals

def _as_xyz(xyz: np.ndarray) -> np.ndarray:
    """Return xyz as float64 (N, 3), or raise ValueError."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 0:
        return arr.reshape(0, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f'xyz must have shape (N, 3), got {arr.shape}')
    return arr


def _as_rgb(rgb: np.ndarray) -> np.ndarray:
    """Return rgb as a uint8 (N, 3) array, or raise ValueError."""
    arr = np.asarray(rgb)
    if arr.ndim == 1 and arr.size == 0:
        return arr.reshape(0, 3).astype(np.uint8)
    if arr.dtype != np.uint8:
        raise ValueError(f'rgb must be uint8, got {arr.dtype}')
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f'rgb must have shape (N, 3), got {arr.shape}')
    return arr
