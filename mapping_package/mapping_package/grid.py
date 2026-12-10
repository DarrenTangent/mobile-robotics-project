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
Log-odds occupancy grid used by the premap builder.

Pure numpy, no ROS. The grid is square, axis aligned and centred on a chosen
origin, in whatever frame the caller works in (odom during the premap run).
``integrate_scan`` takes points already in the grid frame; ``integrate_cloud``
takes points in the sensor frame plus the ``Rigid2D`` that moves them in.

Cell (ix, iy) covers x in [x0 + ix * res, x0 + (ix + 1) * res) and likewise
for y, where (x0, y0) is the world position of the lower left corner. Arrays
are indexed [iy, ix] so they print and save as images with y up after a flip.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mapping_package.config import GridConfig
    from mapping_package.geometry import Rigid2D

_CHUNK_ROWS = 20_000


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _check_prob(name: str, p: float) -> float:
    p = float(p)
    if not math.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError(f'{name} must be strictly between 0 and 1, got {p}')
    return p


class LogOddsGrid:
    """
    Square log-odds occupancy grid with scan integration.

    Unobserved cells hold log-odds 0 (probability 0.5). Each scan adds the
    hit increment once per cell and the miss increment once per cell, however
    many points fall in it, so a dense cloud does not saturate a cell in a
    single frame. A cell hit in a scan is never also marked free in that scan.
    """

    def __init__(
        self,
        *,
        resolution_m: float,
        half_size_m: float,
        p_hit: float,
        p_miss: float,
        p_min: float,
        p_max: float,
        center_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """
        Build an empty grid covering [-half_size_m, half_size_m] per axis.

        Every parameter except center_xy is required: no hidden defaults.
        p_hit must exceed 0.5 and p_miss must be below 0.5. The clamp
        p_min must be below 0.5 and p_max above it.
        """
        resolution_m = float(resolution_m)
        half_size_m = float(half_size_m)
        if not math.isfinite(resolution_m) or resolution_m <= 0.0:
            raise ValueError(f'resolution_m must be positive, got {resolution_m}')
        if not math.isfinite(half_size_m) or half_size_m <= 0.0:
            raise ValueError(f'half_size_m must be positive, got {half_size_m}')
        if half_size_m < resolution_m:
            raise ValueError('half_size_m must be at least one resolution_m')
        p_hit = _check_prob('p_hit', p_hit)
        p_miss = _check_prob('p_miss', p_miss)
        p_min = _check_prob('p_min', p_min)
        p_max = _check_prob('p_max', p_max)
        if p_hit <= 0.5:
            raise ValueError(f'p_hit must be above 0.5, got {p_hit}')
        if p_miss >= 0.5:
            raise ValueError(f'p_miss must be below 0.5, got {p_miss}')
        if p_min >= 0.5 or p_max <= 0.5:
            raise ValueError('need p_min below 0.5 and p_max above 0.5')
        cx, cy = float(center_xy[0]), float(center_xy[1])
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError('center_xy must be finite')

        self._res = resolution_m
        self._half = half_size_m
        self._model = (p_hit, p_miss, p_min, p_max)
        self._n = int(math.ceil(2.0 * half_size_m / resolution_m))  # noqa: RUF046
        extent = self._n * resolution_m
        self._x0 = cx - extent / 2.0
        self._y0 = cy - extent / 2.0
        self._l_hit = _logit(p_hit)
        self._l_miss = _logit(p_miss)
        self._l_min = _logit(p_min)
        self._l_max = _logit(p_max)
        self._log_odds = np.zeros((self._n, self._n), dtype=np.float32)

    @classmethod
    def from_config(
        cls,
        config: GridConfig,
        *,
        center_xy: tuple[float, float] = (0.0, 0.0),
    ) -> LogOddsGrid:
        """Build an empty grid from the ``grid`` section of mapping.yaml."""
        return cls(
            resolution_m=config.resolution_m,
            half_size_m=config.half_size_m,
            p_hit=config.p_hit,
            p_miss=config.p_miss,
            p_min=config.p_min,
            p_max=config.p_max,
            center_xy=center_xy,
        )

    @property
    def resolution_m(self) -> float:
        """Cell edge length in metres."""
        return self._res

    @property
    def size(self) -> int:
        """Return number of cells along each axis."""
        return self._n

    @property
    def origin_xy(self) -> tuple[float, float]:
        """World position of the lower left corner of cell (0, 0)."""
        return (self._x0, self._y0)

    @property
    def half_size_m(self) -> float:
        """Return the half size in metres that the grid was built with."""
        return self._half

    @property
    def model(self) -> tuple[float, float, float, float]:
        """Return (p_hit, p_miss, p_min, p_max), the update model in use."""
        return self._model

    @property
    def center_xy(self) -> tuple[float, float]:
        """Return the world position of the grid centre."""
        extent = self._n * self._res
        return (self._x0 + extent / 2.0, self._y0 + extent / 2.0)

    def load_log_odds(self, array: np.ndarray) -> None:
        """
        Replace the stored log-odds, for restoring a saved grid.

        Inputs:  array of shape (size, size), indexed [iy, ix], all finite.
        Outputs: none. The grid keeps its own float32 copy of the values.
        Errors:  ValueError if the shape is wrong or any value is not finite.
        """
        arr = np.asarray(array, dtype=np.float32)
        if arr.shape != (self._n, self._n):
            raise ValueError(f'log-odds must have shape {(self._n, self._n)}, '
                             f'got {arr.shape}')
        if not np.isfinite(arr).all():
            raise ValueError('log-odds contain NaN or infinity')
        self._log_odds = arr.copy()

    @property
    def log_odds(self) -> np.ndarray:
        """Read-only view of the log-odds array, indexed [iy, ix]."""
        view = self._log_odds.view()
        view.flags.writeable = False
        return view

    def world_to_cell(
        self, xy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Map world points (N, 2) to cell indices.

        Returns (ix, iy, inside). Indices of points outside the grid are
        clipped to a valid cell; always apply the inside mask before use.
        """
        xy = _as_points(xy)
        fx = np.floor((xy[:, 0] - self._x0) / self._res)
        fy = np.floor((xy[:, 1] - self._y0) / self._res)
        with np.errstate(invalid='ignore'):
            inside = (fx >= 0) & (fx < self._n) & (fy >= 0) & (fy < self._n)
        inside &= np.isfinite(xy).all(axis=1)
        ix = np.clip(np.nan_to_num(fx, nan=0.0), 0, self._n - 1).astype(np.int64)
        iy = np.clip(np.nan_to_num(fy, nan=0.0), 0, self._n - 1).astype(np.int64)
        return ix, iy, inside

    def cell_to_world(self, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        """Return cell centres, shape (N, 2), for index arrays ix and iy."""
        ix = np.asarray(ix, dtype=np.float64)
        iy = np.asarray(iy, dtype=np.float64)
        x = self._x0 + (ix + 0.5) * self._res
        y = self._y0 + (iy + 0.5) * self._res
        return np.stack([np.atleast_1d(x), np.atleast_1d(y)], axis=1)

    def integrate_scan(
        self,
        sensor_xy: tuple[float, float],
        hits_xy: np.ndarray,
        *,
        max_range_m: float,
        free_only_xy: np.ndarray | None = None,
    ) -> int:
        """
        Integrate one scan: carve free space along each ray, mark the hits.

        sensor_xy and hits_xy must already be in the grid frame. Points that
        are non-finite or farther than max_range_m from the sensor are
        ignored. free_only_xy, if given, are ray ends that only carve free
        space (rays cut at max_range_m whose hit lies beyond it); they are
        not range checked. Returns the number of hit points used.
        """
        max_range_m = float(max_range_m)
        if not math.isfinite(max_range_m) or max_range_m <= 0.0:
            raise ValueError(f'max_range_m must be positive, got {max_range_m}')
        sx, sy = float(sensor_xy[0]), float(sensor_xy[1])
        if not (math.isfinite(sx) and math.isfinite(sy)):
            raise ValueError('sensor_xy must be finite')
        pts = _as_points(hits_xy)
        if pts.shape[0] == 0 and free_only_xy is None:
            return 0
        d = pts - np.array([sx, sy])
        dist = np.hypot(d[:, 0], d[:, 1])
        # NaN <= x is False, which is what we want.  numpy 1.17 (Ubuntu
        # 20.04, Foxy) also warns about it, so silence that one warning.
        with np.errstate(invalid='ignore'):
            keep = np.isfinite(dist) & (dist <= max_range_m)
        pts, dist = pts[keep], dist[keep]
        if free_only_xy is not None:
            extra = _as_points(free_only_xy)
            extra = extra[np.isfinite(extra).all(axis=1)]
            free_pts = np.vstack([pts, extra])
            free_dist = np.hypot(free_pts[:, 0] - sx, free_pts[:, 1] - sy)
        else:
            free_pts, free_dist = pts, dist
        if free_pts.shape[0] == 0:
            return 0

        free_flat = self._free_cells((sx, sy), free_pts, free_dist)
        ix, iy, inside = self.world_to_cell(pts)
        hit_flat = np.unique(iy[inside] * self._n + ix[inside])
        free_flat = np.setdiff1d(free_flat, hit_flat, assume_unique=True)

        flat = self._log_odds.reshape(-1)
        flat[free_flat] += self._l_miss
        flat[hit_flat] += self._l_hit
        np.clip(flat, self._l_min, self._l_max, out=flat)
        return int(pts.shape[0])

    def integrate_cloud(
        self,
        sensor_to_grid: Rigid2D,
        points_sensor_xy: np.ndarray,
        *,
        max_range_m: float,
    ) -> int:
        """
        Integrate one scan given in the sensor frame.

        ``sensor_to_grid`` is ``T_grid_sensor``. Its translation is the sensor
        position, and its rotation and translation move the points into the
        grid frame. Returns the number of points used.
        """
        pts = _as_points(points_sensor_xy)
        in_grid = sensor_to_grid.apply(pts)
        origin = sensor_to_grid.apply((0.0, 0.0))
        return self.integrate_scan(
            (float(origin[0]), float(origin[1])), in_grid, max_range_m=max_range_m)

    def integrate_hits_only(self, hits_xy: np.ndarray) -> int:
        """Mark hit cells without carving free space. Returns cells updated."""
        pts = _as_points(hits_xy)
        ix, iy, inside = self.world_to_cell(pts)
        hit_flat = np.unique(iy[inside] * self._n + ix[inside])
        flat = self._log_odds.reshape(-1)
        flat[hit_flat] += self._l_hit
        np.clip(flat, self._l_min, self._l_max, out=flat)
        return int(hit_flat.size)

    def probability(self) -> np.ndarray:
        """Occupancy probability per cell, float32, 0.5 where unobserved."""
        return (1.0 / (1.0 + np.exp(-self._log_odds.astype(np.float64)))).astype(
            np.float32)

    def observed_mask(self) -> np.ndarray:
        """Return a mask of cells that have been updated and are not at 0.5."""
        return self._log_odds != 0.0

    def occupied_mask(self, p_occupied: float) -> np.ndarray:
        """Return a mask of cells at or above probability p_occupied (0.5 to 1)."""
        return self._log_odds >= _logit(_check_open('p_occupied', p_occupied, 0.5, 1.0))

    def free_mask(self, p_free: float) -> np.ndarray:
        """Return a mask of cells at or below probability p_free (0 to 0.5)."""
        return self._log_odds <= _logit(_check_open('p_free', p_free, 0.0, 0.5))

    def unknown_mask(self, p_free: float, p_occupied: float) -> np.ndarray:
        """Return a mask of cells that are neither free nor occupied."""
        return ~(self.free_mask(p_free) | self.occupied_mask(p_occupied))

    def _free_cells(
        self,
        sensor: tuple[float, float],
        pts: np.ndarray,
        dist: np.ndarray,
    ) -> np.ndarray:
        """Flat indices of cells crossed by rays, excluding each end point."""
        step = self._res * 0.5
        out = []
        sensor_arr = np.array(sensor)
        for lo in range(0, pts.shape[0], _CHUNK_ROWS):
            p = pts[lo:lo + _CHUNK_ROWS]
            dd = dist[lo:lo + _CHUNK_ROWS]
            n_steps = np.maximum(np.ceil(dd / step).astype(np.int64), 1)
            k = np.arange(int(n_steps.max()))[None, :]
            valid = k < n_steps[:, None]
            frac = k / n_steps[:, None]
            xs = sensor_arr[0] + frac * (p[:, 0:1] - sensor_arr[0])
            ys = sensor_arr[1] + frac * (p[:, 1:2] - sensor_arr[1])
            xy = np.stack([xs[valid], ys[valid]], axis=1)
            ix, iy, inside = self.world_to_cell(xy)
            out.append(np.unique(iy[inside] * self._n + ix[inside]))
        if not out:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(out))


def _as_points(xy: np.ndarray) -> np.ndarray:
    arr = np.asarray(xy, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 0:
        return arr.reshape(0, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f'points must have shape (N, 2), got {arr.shape}')
    return arr


def _check_open(name: str, value: float, low: float, high: float) -> float:
    v = float(value)
    if not math.isfinite(v) or not low < v < high:
        raise ValueError(f'{name} must be in ({low}, {high}), got {v}')
    return v
