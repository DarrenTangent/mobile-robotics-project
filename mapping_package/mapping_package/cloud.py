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
Point cloud filtering for the premap, on plain arrays.

One call, ``process_cloud``, turns one camera frame into obstacle points:
x, y of every point high enough above the floor to be an obstacle, ready to
mark grid cells as occupied.

The map is 2D, so there is no upper height limit: anything at or above
``obstacle_z_min_m`` blocks the car and is an obstacle.  The known risk is a
low ceiling or overhead fitting seen by the camera, which would become a
phantom obstacle; ``max_range_m`` limits how far away that can happen.

Corner sheets are not found here.  The YOLO model detects them (colour and
image position), and the premap builder turns those detections into map
positions.  Colour is therefore not read from the cloud.

Pure numpy, no ROS.  ``cloud_msg.py`` reads the ``PointCloud2`` bytes.

Frame assumption (the caller must supply points in this frame)
    A camera-level frame: origin at the camera, z up, no tilt.  x and y may
    point any way in the floor plane (ranges and heights do not depend on
    it).  Height above the floor is then ``z + camera_height_m``.

Ranges are straight-line distances from the camera.  Output x, y values stay
in the input frame.  ``premap.PremapRecorder`` builds this frame by rotating
the points with the full 3D rotation of ``T_odom_camera`` (odom's axes, origin
at the camera), then adds the camera's odom x, y to the output.
"""

from __future__ import annotations

import dataclasses

from mapping_package.config import CloudConfig
import numpy as np

__all__ = [
    'CloudResult',
    'CloudStats',
    'process_cloud',
]


@dataclasses.dataclass(frozen=True)
class CloudStats:
    """
    Counts from one ``process_cloud`` call, for the status log.

    Fields
        n_input:    points in the cloud as given.
        n_used:     points left after stride, finite check and range limits.
        n_obstacle: points at or above the obstacle height.
    """

    n_input: int
    n_used: int
    n_obstacle: int


@dataclasses.dataclass(frozen=True)
class CloudResult:
    """
    The output of ``process_cloud``.

    Fields
        obstacle_xy: float64 array (M, 2), x and y of the obstacle points.
        stats:       a ``CloudStats`` with the counts.
    """

    obstacle_xy: np.ndarray
    stats: CloudStats


def process_cloud(
    xyz: np.ndarray,
    cloud: CloudConfig,
    camera_height_m: float,
) -> CloudResult:
    """
    Filter one camera frame down to its obstacle points.

    Inputs
        xyz: float array (N, 3) in the camera-level frame (see module note).
             Any float dtype; an empty array of shape (0,) is accepted.
        cloud: the ``cloud`` section of mapping.yaml.
        camera_height_m: ``robot.camera_height_m``, metres above the floor.
    Outputs
        A ``CloudResult``.  The input array is never changed.
    Errors
        ValueError if xyz does not have shape (N, 3), or the camera height
        is not a positive finite number.

    Steps, in order
        1. keep every ``stride``-th point;
        2. drop points that are NaN or infinite (the ZED gives NaN where
           depth is invalid);
        3. drop points closer than ``min_range_m`` or farther than
           ``max_range_m`` (edges kept);
        4. height above floor = z + camera_height_m;
        5. obstacle points: height at least ``obstacle_z_min_m``.
    """
    xyz = _as_xyz(xyz)
    camera_height_m = float(camera_height_m)
    if not np.isfinite(camera_height_m) or camera_height_m <= 0.0:
        raise ValueError(f'camera_height_m must be positive, got {camera_height_m}')
    n_input = int(xyz.shape[0])

    # Steps 1 to 3: thin out, then drop bad and out-of-range points.
    xyz = xyz[::cloud.stride]
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    dist = np.linalg.norm(xyz, axis=1)
    xyz = xyz[(dist >= cloud.min_range_m) & (dist <= cloud.max_range_m)]

    # Steps 4 and 5: keep what is high enough to block the car.
    obstacle = xyz[:, 2] + camera_height_m >= cloud.obstacle_z_min_m

    stats = CloudStats(
        n_input=n_input,
        n_used=int(xyz.shape[0]),
        n_obstacle=int(obstacle.sum()),
    )
    return CloudResult(obstacle_xy=xyz[obstacle][:, :2], stats=stats)


def _as_xyz(xyz: np.ndarray) -> np.ndarray:
    """Return xyz as a float64 (N, 3) array (a copy only when needed), or raise ValueError."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 0:
        return arr.reshape(0, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f'xyz must have shape (N, 3), got {arr.shape}')
    return arr
