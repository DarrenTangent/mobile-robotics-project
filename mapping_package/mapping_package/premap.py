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
Phase 1 recording: turn camera frames plus their TF pose into the premap grid.

``PremapRecorder`` is everything ``premap_builder_node`` does apart from ROS:
the node reads each cloud and its TF transform and hands them over here.

Per frame
    1. Rotate the points by the full 3D rotation of ``T_odom_camera``.  The
       result has odom's axes (z up, no roll or pitch) with its origin still
       at the camera, which is the camera-level frame ``cloud.py`` expects.
       A yaw rotation changes neither ranges nor heights, so it does no harm.
    2. ``process_cloud`` keeps the obstacle points (height = z +
       ``robot.camera_height_m``; the camera's odom z is not used, so slow
       vertical odom drift does not shift heights).
    3. Add the camera's odom x, y, then apply the running correction (the
       drift found so far, identity at the start).
    4. Heading correction (``heading.HeadingCorrector``): turn the frame
       about the camera so its wall points line up with the court axes, and
       fold the turn into the running correction, so the next frame starts
       from it.  It uses points up to ``cloud.max_range_m``, because it
       needs far walls.
    5. Keep the points within ``cloud.grid_max_range_m`` of the camera
       (far stereo depth is noisy: on the real court far hits overwrote
       cells already seen clear from close up).  Group them by grid cell
       and integrate: each hit cell
       is marked once, and free space is carved along one ray from the
       camera to the centre of each hit cell.

The grid is therefore in a corrected odom frame: it starts as odom and does
not follow odom's later drift.

Carving one ray per hit cell rather than per point gives the same hit cells
and nearly the same free cells (a ray end moves at most half a cell
diagonal; on a synthetic scattered scene 3.5 % of free cells differ, both
ways, mostly next to hits).  It is about 20 times faster on a ZED-sized
frame (synthetic frame, development machine, not measured on the Jetson).  Obstacle
points outside the grid keep their own ray, so they still carve the cells
inside it.

This relies on the odom frame being gravity aligned (z straight up), which
is unverified for the ZED odom.  Free space is only carved along rays that
end on an obstacle; floor points do not clear cells.

Pure Python and numpy, no ROS.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math
from pathlib import Path

from mapping_package.cloud import process_cloud
from mapping_package.config import MappingConfig
from mapping_package.geometry import matrix_from_transform
from mapping_package.grid import LogOddsGrid
from mapping_package.heading import HeadingCorrector
from mapping_package.io_utils import save_raw_grid
import numpy as np

__all__ = [
    'FrameStats',
    'OCCUPANCY_FREE',
    'OCCUPANCY_OCCUPIED',
    'OCCUPANCY_UNKNOWN',
    'PremapRecorder',
    'RecorderTotals',
    'occupancy_values',
]

# Cell values of nav_msgs/OccupancyGrid.
OCCUPANCY_UNKNOWN = -1
OCCUPANCY_FREE = 0
OCCUPANCY_OCCUPIED = 100


@dataclasses.dataclass(frozen=True)
class FrameStats:
    """
    Counts from one ``PremapRecorder.add_frame`` call.

    Fields
        n_input:      points in the frame as given.
        n_used:       points left after stride, finite check and range limits.
        n_obstacle:   points at or above the obstacle height.
        n_hit_cells:  grid cells marked: those holding an obstacle point
                      within ``cloud.grid_max_range_m`` (each marked once).
        turned:       True if the heading correction turned this frame.
        turn_deg:     that turn, degrees (0 if not turned).
        correction:   the running correction after this frame: odom
                      (x, y, yaw) to grid, metres and radians.
        contrast:     the heading peak contrast of this frame (0 when it
                      was not measured).
        heading_event: '' or a ``heading.EVENT_*`` name: the court axis was
                      set (locked) or dropped (unlocked) on this frame, or
                      a large heading error was turned out (recovered).
    """

    n_input: int
    n_used: int
    n_obstacle: int
    n_hit_cells: int
    turned: bool = False
    turn_deg: float = 0.0
    correction: tuple[float, float, float] = (0.0, 0.0, 0.0)
    contrast: float = 0.0
    heading_event: str = ''


@dataclasses.dataclass(frozen=True)
class RecorderTotals:
    """
    Running totals since the recorder was made, for the status log.

    Fields
        frames:     frames added.
        n_input:    points received.
        n_obstacle: obstacle points found.
        n_occupied: grid cells at or above ``grid.p_occupied`` now.
        n_turned:   frames turned by the heading correction.
        correction: the running correction now, (x, y, yaw) as in
                    ``FrameStats``.
        axis_deg:   the court axis in the grid frame, degrees (mod 90),
                    or None until the heading correction has set it.
    """

    frames: int
    n_input: int
    n_obstacle: int
    n_occupied: int
    n_turned: int = 0
    correction: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis_deg: float | None = None


def occupancy_values(grid: LogOddsGrid, p_free: float, p_occupied: float) -> np.ndarray:
    """
    Return the grid as ``nav_msgs/OccupancyGrid`` cell values.

    Inputs:  the grid, and the ``grid.p_free`` and ``grid.p_occupied``
             thresholds from mapping.yaml.
    Outputs: int8 array of length size * size: 100 where the probability is
             at or above p_occupied, 0 where it is at or below p_free, -1
             elsewhere (including unobserved cells).  Row-major with row 0
             at the grid's lower edge (lowest y) and column 0 at its left
             edge, which is the order OccupancyGrid expects with
             ``info.origin`` at ``grid.origin_xy``.
    Errors:  ValueError from the grid if p_free is not in (0, 0.5) or
             p_occupied is not in (0.5, 1).
    """
    values = np.full(grid.log_odds.shape, OCCUPANCY_UNKNOWN, dtype=np.int8)
    values[grid.free_mask(p_free)] = OCCUPANCY_FREE
    values[grid.occupied_mask(p_occupied)] = OCCUPANCY_OCCUPIED
    return values.reshape(-1)


class PremapRecorder:
    """Builds the premap log-odds grid, one camera frame at a time."""

    def __init__(
        self,
        config: MappingConfig,
        *,
        center_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """
        Make an empty grid from ``config.grid``.

        Inputs:  the loaded mapping.yaml, and the grid centre in odom
                 (default the odom origin, where the premap drive starts).
        Outputs: none.
        Errors:  ValueError from ``LogOddsGrid`` for a bad centre.
        """
        self._config = config
        self._grid = LogOddsGrid.from_config(config.grid, center_xy=center_xy)
        self._frames = 0
        self._n_input = 0
        self._n_obstacle = 0
        self._n_turned = 0
        self._heading = HeadingCorrector(config.heading, config.grid.resolution_m)

    @property
    def grid(self) -> LogOddsGrid:
        """The grid being built, in the corrected odom frame (``ros.premap_frame``)."""
        return self._grid

    def add_frame(
        self,
        xyz_camera: np.ndarray,
        translation: Sequence[float] | np.ndarray,
        quaternion: Sequence[float] | np.ndarray,
    ) -> FrameStats:
        """
        Integrate one camera frame into the grid.

        Inputs
            xyz_camera: float array (N, 3), points in the camera's TF frame
                        (as read from the PointCloud2), NaN allowed.
            translation, quaternion: ``T_odom_camera`` from TF, (x, y, z)
                        and (x, y, z, w).
        Outputs
            A ``FrameStats``.  The grid is updated in place.
        Errors
            ValueError for a bad point array shape or a bad transform
            (non-finite translation, all-zero quaternion).  The grid is not
            changed when this is raised.
        """
        matrix = matrix_from_transform(translation, quaternion)
        xyz = np.asarray(xyz_camera, dtype=np.float64)
        if xyz.ndim == 1 and xyz.size == 0:
            xyz = xyz.reshape(0, 3)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f'xyz_camera must have shape (N, 3), got {xyz.shape}')

        # Step 1: rotate into odom's axes, origin still at the camera.  NaN
        # points stay NaN and are dropped by process_cloud; silence the
        # warning the product gives on them (numpy 1.17).
        with np.errstate(invalid='ignore'):
            levelled = xyz @ matrix[:3, :3].T
        # Step 2: obstacle points, x and y relative to the camera.
        result = process_cloud(levelled, self._config.cloud, self._config.robot.camera_height_m)
        # Step 3: move to odom, then by the running correction.
        camera_odom = np.array([matrix[0, 3], matrix[1, 3]])
        correction = self._heading.correction
        hits = correction.apply(result.obstacle_xy + camera_odom)
        camera = correction.apply(camera_odom)
        # Step 4: heading correction from the court axes.
        hits, camera, step = self._heading.correct(hits, camera)
        self._n_turned += int(step.turned)
        # Step 5: keep the points within grid_max_range_m of the camera, one
        # ray per hit cell, integrate.
        camera_xy = (float(camera[0]), float(camera[1]))
        grid_range = self._config.cloud.grid_max_range_m
        near = np.hypot(hits[:, 0] - camera_xy[0], hits[:, 1] - camera_xy[1]) <= grid_range
        ends, n_hit_cells = self._ray_ends(hits[near])
        # Points already passed the range limit; a cell centre can sit up to
        # half a cell diagonal farther out, so widen the limit by that much.
        reach = grid_range + self._grid.resolution_m * math.sqrt(0.5)
        self._grid.integrate_scan(camera_xy, ends, max_range_m=reach)

        self._frames += 1
        self._n_input += result.stats.n_input
        self._n_obstacle += result.stats.n_obstacle
        return FrameStats(
            n_input=result.stats.n_input,
            n_used=result.stats.n_used,
            n_obstacle=result.stats.n_obstacle,
            n_hit_cells=n_hit_cells,
            turned=step.turned,
            turn_deg=step.turn_deg,
            correction=self.correction(),
            contrast=step.contrast,
            heading_event=step.event,
        )

    @property
    def axis_deg(self) -> float | None:
        """The court axis in the grid frame (degrees, mod 90), or None until set."""
        return self._heading.axis_deg

    def correction(self) -> tuple[float, float, float]:
        """Return the running correction, odom to grid, as (x, y, yaw)."""
        c = self._heading.correction
        return (c.tx, c.ty, c.yaw)

    def _ray_ends(self, hits: np.ndarray) -> tuple[np.ndarray, int]:
        """
        Return the ray end points for one frame and the number of hit cells.

        Inputs:  obstacle points (N, 2) in odom.
        Outputs: (ends, n_cells): the centre of every distinct cell holding a
                 point, followed by the points outside the grid unchanged;
                 and the number of distinct cells.
        """
        n = self._grid.size
        ix, iy, inside = self._grid.world_to_cell(hits)
        flat = np.unique(iy[inside] * n + ix[inside])
        centres = self._grid.cell_to_world(flat % n, flat // n)
        return np.vstack([centres, hits[~inside]]), int(flat.size)

    def totals(self) -> RecorderTotals:
        """Return the running totals, including the current occupied cell count."""
        occupied = self._grid.occupied_mask(self._config.grid.p_occupied)
        return RecorderTotals(
            frames=self._frames,
            n_input=self._n_input,
            n_obstacle=self._n_obstacle,
            n_occupied=int(occupied.sum()),
            n_turned=self._n_turned,
            correction=self.correction(),
            axis_deg=self.axis_deg,
        )

    def occupancy(self) -> np.ndarray:
        """Return ``occupancy_values`` of the grid with the mapping.yaml thresholds."""
        return occupancy_values(
            self._grid, self._config.grid.p_free, self._config.grid.p_occupied)

    def save(self, path: str | Path, *, frame_id: str) -> None:
        """
        Write the grid to ``raw_grid.npz`` (atomic write).

        Inputs:  the file path, and the name of the frame the grid is in
                 (the corrected odom frame, ``ros.premap_frame``).
        Outputs: none.
        Errors:  ValueError for an empty frame_id; DataFileError if the file
                 cannot be written.
        """
        save_raw_grid(path, self._grid, frame_id=frame_id)
