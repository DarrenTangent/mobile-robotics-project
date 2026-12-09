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
Heading correction of premap frames from the court axes.

Odom heading drift shears the premap into a parallelogram.  The court walls
form a rectangle, so in a frame placed with the right heading the wall
points line up with the court axes (modulo 90 degrees).

Sharpness
    ``axis_sharpness``: turn the points, count them in bins along x and
    along y, and sum the squared counts.  Walls parallel to the turned axes
    make tall bins, so the turn that matches the court axes scores highest.
    The points are first reduced to one per small square, so a tall wall,
    which gives many points at the same x, y, counts once per place.

Per frame (``HeadingCorrector``)
    1. The first frame with a clear peak sets the court axis (searched over
       the whole 90 degrees).
    2. Each later frame, already moved by the running correction, is
       searched within ``search_yaw_deg`` of the axis.  The frame is turned
       about the camera by ``gain`` times the difference; a fraction, so the
       per-frame noise of a few tenths of a degree averages out while drift
       is still followed.
    3. The turn is folded into the running correction, so the next frame
       starts from it.

Each frame is measured against the axes, not against the map, so heading
error does not build up.  A frame is left as it is when its peak is no more
than ``min_contrast`` above the sharpness ``search_yaw_deg`` either side of
it (few walls in view, or seen edge on) or the peak is on the window edge.

Distance (scale) error is not corrected here; ``walls.py`` measures it
from the court size.

Pure Python and numpy, no ROS.
"""

from __future__ import annotations

import dataclasses
import math

from mapping_package.config import HeadingConfig
from mapping_package.geometry import Rigid2D
import numpy as np

__all__ = [
    'HeadingCorrector',
    'HeadingStep',
    'axis_sharpness',
    'court_axis',
]

# Coarse step of the axis search, radians; refined at ``FINE_STEP``.
COARSE_STEP = math.radians(1.0)
FINE_STEP = math.radians(0.1)


@dataclasses.dataclass(frozen=True)
class HeadingStep:
    """
    What ``HeadingCorrector.correct`` did to one frame.

    ``turned`` is True if the frame was turned, by ``turn_deg`` degrees
    about the camera.  ``contrast`` is the peak contrast of the frame (0
    when it was not measured).
    """

    turned: bool
    turn_deg: float
    contrast: float


class HeadingCorrector:
    """Keeps the running correction from odom to the grid and turns each frame."""

    def __init__(self, config: HeadingConfig, bin_m: float) -> None:
        """Start with no correction and no court axis; ``bin_m`` is the histogram bin."""
        self._config = config
        self._bin_m = bin_m
        self._axis: float | None = None
        self.correction = Rigid2D.identity()

    @property
    def axis_deg(self) -> float | None:
        """Return the court axis in the grid frame (degrees, mod 90), once set."""
        return None if self._axis is None else math.degrees(self._axis)

    def correct(self, hits_xy: np.ndarray,
                camera_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, HeadingStep]:
        """
        Turn one frame towards the court axes.

        Inputs:  the frame's obstacle points (N, 2) and camera position (2,)
                 in the grid frame, already moved by ``correction``.
        Outputs: the points and camera position after this frame's turn, and
                 a ``HeadingStep``.  ``correction`` is updated.
        """
        config = self._config
        window = math.radians(config.search_yaw_deg)
        if window == 0.0 or len(hits_xy) < config.min_points:
            return hits_xy, camera_xy, HeadingStep(False, 0.0, 0.0)
        if self._axis is None:
            axis, contrast = court_axis(hits_xy, self._bin_m)
            if contrast >= config.min_contrast:
                self._axis = axis
            return hits_xy, camera_xy, HeadingStep(False, 0.0, contrast)
        estimate, contrast = court_axis(
            hits_xy, self._bin_m, centre=self._axis, half_window=window)
        error = self._axis - estimate
        if contrast < config.min_contrast or abs(error) >= window - FINE_STEP:
            return hits_xy, camera_xy, HeadingStep(False, 0.0, contrast)
        turn = _about(config.gain * error, camera_xy)
        self.correction = turn @ self.correction
        return (turn.apply(hits_xy), turn.apply(camera_xy),
                HeadingStep(True, math.degrees(turn.yaw), contrast))


def axis_sharpness(points_xy: np.ndarray, yaws: np.ndarray, bin_m: float) -> np.ndarray:
    """
    Return how well the points line up with the axes after each turn.

    The points are reduced to one per square of ``bin_m / 4`` (their mean).
    For each yaw they are turned by ``-yaw`` and counted in bins of
    ``bin_m`` along x and along y, each point split between its two nearest
    bins (so the value changes smoothly with the turn); the value is the
    sum of squared counts of both histograms over N^2.  The yaw of the court axes (mod 90 degrees)
    gives the largest value.
    """
    points = _thin(np.asarray(points_xy, dtype=np.float64).reshape(-1, 2), bin_m / 4)
    out = np.zeros(len(yaws))
    if len(points) == 0:
        return out
    for k, yaw in enumerate(yaws):
        turned = _turn(points, -float(yaw))
        for axis in (0, 1):
            position = turned[:, axis] / bin_m
            bins = np.floor(position)
            frac = position - bins
            index = (bins - bins.min()).astype(np.int64)
            counts = (np.bincount(index, weights=1.0 - frac, minlength=index.max() + 2)
                      + np.bincount(index + 1, weights=frac, minlength=index.max() + 2))
            out[k] += float(np.dot(counts, counts))
    return out / float(len(points)) ** 2


def court_axis(
    points_xy: np.ndarray,
    bin_m: float,
    *,
    centre: float = 0.0,
    half_window: float = math.pi / 4,
) -> tuple[float, float]:
    """
    Return the yaw in ``centre +- half_window`` that best lines the points up with the axes.

    A pass at ``COARSE_STEP`` is refined at ``FINE_STEP`` around its best,
    then by a parabola through the best value and its two neighbours.
    Returns (yaw in radians, contrast): contrast is the best sharpness over
    the larger of the two at ``half_window`` either side of the best yaw,
    minus 1, so near 0 when there is no clear peak.  It does not depend on
    where in the window the peak is.
    """
    n = max(1, math.floor(half_window / COARSE_STEP))
    coarse = centre + np.arange(-n, n + 1) * COARSE_STEP
    best = float(coarse[int(np.argmax(axis_sharpness(points_xy, coarse, bin_m)))])
    m = math.ceil(COARSE_STEP / FINE_STEP)
    fine = best + np.arange(-m, m + 1) * FINE_STEP
    fine = fine[np.abs(fine - centre) <= half_window + 1e-12]
    sharp = axis_sharpness(points_xy, fine, bin_m)
    i = int(np.argmax(sharp))
    edges = axis_sharpness(
        points_xy, np.array([fine[i] - half_window, fine[i] + half_window]), bin_m)
    yaw = float(fine[i])
    if 0 < i < len(fine) - 1:
        a, b, c = sharp[i - 1], sharp[i], sharp[i + 1]
        if a - 2 * b + c < 0:
            yaw += 0.5 * FINE_STEP * (a - c) / (a - 2 * b + c)
    contrast = float(sharp[i]) / float(edges.max()) - 1.0 if edges.max() > 0 else 0.0
    return yaw, contrast


def _about(yaw: float, pivot: np.ndarray) -> Rigid2D:
    """Return the turn by ``yaw`` about ``pivot``."""
    c, s = math.cos(yaw), math.sin(yaw)
    px, py = float(pivot[0]), float(pivot[1])
    return Rigid2D(cos=c, sin=s, tx=px - (c * px - s * py), ty=py - (s * px + c * py))


def _thin(points: np.ndarray, cell_m: float) -> np.ndarray:
    """Return the mean of the points in each occupied square of ``cell_m``."""
    if len(points) == 0:
        return points
    keys = np.floor(points / cell_m).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse)
    return np.stack([np.bincount(inverse, weights=points[:, 0]) / counts,
                     np.bincount(inverse, weights=points[:, 1]) / counts], axis=1)


def _turn(xy: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]], axis=1)
