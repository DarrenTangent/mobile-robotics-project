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
Fit the court walls in the premap grid and fix the map frame.

Input: the occupied cell centres of the premap grid (``odom_premap`` frame)
and the start position, the odom origin, which lies in the
``premap_start_zone`` corner zone.

Steps
    1. Axes: sequential RANSAC finds the longest straight runs of occupied
       cells.  The court is a rectangle, so the wall directions agree modulo
       90 degrees.  The inlier-weighted mean direction of the lines that
       agree with the strongest one (within ``angle_tolerance_deg``) gives
       the court axes.
    2. Positions: in court-aligned axes each wall is a dense band of points.
       On each axis, bands of at least ``min_inliers`` points on either side
       of the start are paired, taking the pair whose spacing is closest to
       the court length or width.  Clutter behind a wall and rows of
       obstacles inside the court lose to the true walls on spacing.
    3. Each wall is refined by a total least squares line fit to its band,
       within the extent of the two walls across it.  All walls must be
       parallel or square to each other within ``angle_tolerance_deg``.
    4. Scale: odom distances can be off by a few percent.  On each axis
       where both walls were found, the wall spacing over the arena.yaml
       size is that axis's scale; ``scale`` is their mean (the scale is
       taken to be the same in all directions).  A warning past
       ``scale_warn``, WallFitError past ``scale_error``.
    5. One missing wall is placed parallel to the opposite wall at the court
       size from arena.yaml times ``scale``, with a warning.  Two missing
       walls are an error.
    6. Corners are the intersections of adjacent walls.  The corner nearest
       the start is the ``premap_start_zone`` corner, and the start must be
       within the zone diagonal (plus ``ransac_threshold_m``) of it.  The
       other corners are labelled counter-clockwise by ``corner_zones_ccw``.
       The wall from ``corner_zones_ccw[0]`` to ``[1]`` is ``first_wall``
       (long or short) and the kinds alternate, so going counter-clockwise
       from ``corner_zones_ccw[i]`` the next wall is ``first_wall`` for even
       i and the other kind for odd i.  A mismatch means the layout, the
       start zone or ``first_wall`` in arena.yaml is wrong, or the list is
       clockwise.
    7. The fitted length and width, divided by ``scale``, are compared with
       arena.yaml: a warning past ``size_warn_m``, WallFitError past
       ``size_error_m``.  With all four walls seen this catches length and
       width scaled differently (usually odom drift during the premap
       drive).

The map frame: origin at the corner of ``corner_zones_ccw[0]``, x along the
wall (``first_wall``) towards the corner of ``corner_zones_ccw[1]``, y
towards the corner of ``corner_zones_ccw[3]``, in true metres: odom
distances are divided by ``scale``.

Limit: walls fix the court only up to the start corner.  Declaring the
diagonally opposite zone as the start passes every check and turns the map
by 180 degrees.

Pure Python and numpy, no ROS.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math

from mapping_package.config import ArenaConfig, MappingConfig, WallsConfig
from mapping_package.errors import WallFitError
from mapping_package.geometry import Rigid2D
from mapping_package.grid import LogOddsGrid
import numpy as np

__all__ = [
    'CourtFit',
    'WallFit',
    'fit_court',
    'fit_court_in_grid',
    'occupied_points',
]

# Most lines the axis search takes out of the points, one after another.
MAX_RANSAC_LINES = 8
# A RANSAC sample whose two points are closer than this (metres) is skipped.
MIN_SAMPLE_SPACING_M = 0.2
# RANSAC samples scored at once; bounds memory at about N * 100 floats.
RANSAC_CHUNK = 100

_HINT_DRIVE = (
    'drive the whole court during the premap so every wall is seen, or lower '
    'walls.min_inliers in mapping.yaml')


@dataclasses.dataclass(frozen=True)
class WallFit:
    """
    One court wall, as a line in the odom frame.

    ``point`` is on the line (the centroid of the inliers), ``direction`` is
    a unit vector along it.  An inferred wall was not seen: it is placed from
    the opposite wall and the court size, and has no inliers.
    """

    point: tuple[float, float]
    direction: tuple[float, float]
    n_inliers: int
    rms_m: float
    inferred: bool


@dataclasses.dataclass(frozen=True)
class CourtFit:
    """
    The fitted court in the odom frame and the map frame it defines.

    ``walls[k]`` runs from the corner of ``corner_zones_ccw[k]`` to the corner
    of ``corner_zones_ccw[k + 1]`` (walls 0 and 2 are of kind ``first_wall``).
    ``corners_odom`` maps each zone colour to its court corner.
    ``length_m`` and ``width_m`` are the fitted sizes in odom metres (means
    of the opposite edges).  ``scale`` is odom metres per true metre.
    ``t_odom_map`` is the rigid part of map to odom: a map point p is
    ``t_odom_map.apply(scale * p)`` in odom; use ``map_to_odom`` and
    ``odom_to_map``.
    """

    walls: tuple[WallFit, ...]
    corners_odom: dict[str, tuple[float, float]]
    length_m: float
    width_m: float
    scale: float
    t_odom_map: Rigid2D
    warnings: tuple[str, ...]

    @property
    def n_inferred(self) -> int:
        """Return how many walls were inferred rather than seen."""
        return sum(1 for wall in self.walls if wall.inferred)

    def odom_to_map(self, points_xy: Sequence[float] | np.ndarray) -> np.ndarray:
        """Move points (..., 2) from odom to the map frame (true metres)."""
        return self.t_odom_map.inverse().apply(points_xy) / self.scale

    def map_to_odom(self, points_xy: Sequence[float] | np.ndarray) -> np.ndarray:
        """Move points (..., 2) from the map frame to odom."""
        return self.t_odom_map.apply(np.asarray(points_xy, dtype=np.float64) * self.scale)

    def corners_map(self) -> dict[str, tuple[float, float]]:
        """Return the corners in the map frame, by zone colour."""
        out = {}
        for colour, xy in self.corners_odom.items():
            mx, my = self.odom_to_map(xy)
            out[colour] = (float(mx), float(my))
        return out


@dataclasses.dataclass(frozen=True)
class _Band:
    centre: float
    count: int


@dataclasses.dataclass(frozen=True)
class _Line:
    point: np.ndarray
    direction: np.ndarray
    n_inliers: int
    rms_m: float
    inferred: bool


def occupied_points(grid: LogOddsGrid, p_occupied: float) -> np.ndarray:
    """Return the centres of the cells at or above ``p_occupied``, shape (N, 2)."""
    # The grid array is indexed [iy, ix].
    iy, ix = np.nonzero(grid.occupied_mask(p_occupied))
    return grid.cell_to_world(ix, iy).reshape(-1, 2)


def fit_court_in_grid(
    grid: LogOddsGrid,
    arena: ArenaConfig,
    config: MappingConfig,
    *,
    start_xy: Sequence[float] = (0.0, 0.0),
    rng: np.random.Generator | None = None,
) -> CourtFit:
    """Fit the court to the occupied cells of a premap grid (see ``fit_court``)."""
    points = occupied_points(grid, config.grid.p_occupied)
    return fit_court(points, arena, config.walls, start_xy=start_xy, rng=rng)


def fit_court(
    points_xy: np.ndarray,
    arena: ArenaConfig,
    walls: WallsConfig,
    *,
    start_xy: Sequence[float] = (0.0, 0.0),
    rng: np.random.Generator | None = None,
) -> CourtFit:
    """
    Fit the four court walls and return the court and its map frame.

    ``points_xy`` are obstacle points (N, 2) in the odom frame, usually the
    occupied cell centres.  ``start_xy`` is the premap start in the same
    frame.  ``rng`` seeds RANSAC; the default is a fixed seed, so a given
    input always gives the same fit.  Raises WallFitError when the court
    cannot be fitted or does not match arena.yaml.
    """
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    start = np.asarray(start_xy, dtype=np.float64).reshape(2)
    if rng is None:
        rng = np.random.default_rng(0)
    if len(points) < walls.min_inliers:
        raise WallFitError(
            'too few occupied cells to fit the court walls',
            n_points=len(points), min_inliers=walls.min_inliers, hint=_HINT_DRIVE)

    tol = math.radians(walls.angle_tolerance_deg)
    theta = _court_axis_angle(_ransac_lines(points, walls, rng), tol)
    t_odom_rot = Rigid2D.from_yaw(theta)
    rot = t_odom_rot.inverse().apply(points)
    start_rot = t_odom_rot.inverse().apply(start)

    u_long, u_pick, v_pick = _pick_walls(rot, start_rot, arena, walls)
    u_size = arena.court_length_m if u_long else arena.court_width_m
    v_size = arena.court_width_m if u_long else arena.court_length_m
    u_pick, v_pick = _drop_glass_wall(arena, u_long, start_rot, (u_pick, v_pick), (u_size, v_size))
    scales = [(pick[1].centre - pick[0].centre) / size
              for pick, size in ((u_pick, u_size), (v_pick, v_size))
              if pick[0] is not None and pick[1] is not None]
    if not scales:
        raise WallFitError('no pair of opposite court walls was found', hint=_HINT_DRIVE)
    scale = float(np.mean(scales))
    warnings = _check_scale(scale, walls)
    lines, line_warnings = _build_lines(
        rot, start_rot, (u_pick, v_pick), (u_size * scale, v_size * scale), walls)
    warnings.extend(line_warnings)
    _check_angles(lines, tol)

    # Corners in court-aligned axes, counter-clockwise: lines are
    # u_lo, u_hi (u = const) and v_lo, v_hi (v = const).
    u_lo, u_hi, v_lo, v_hi = lines
    corners_rot = [
        _intersect(u_lo, v_lo), _intersect(u_hi, v_lo),
        _intersect(u_hi, v_hi), _intersect(u_lo, v_hi)]
    # Edge k runs from corner k to corner k + 1.
    edges_rot = [v_lo, u_hi, v_hi, u_lo]

    distances = [float(np.hypot(*(c - start_rot))) for c in corners_rot]
    j = int(np.argmin(distances))
    limit = (arena.zone_diagonal_m + walls.start_margin_m) * scale + walls.ransac_threshold_m
    if distances[j] > limit:
        raise WallFitError(
            'the premap start is not in a corner zone of the fitted court',
            distance_to_nearest_corner_m=round(distances[j], 3), limit_m=round(limit, 3),
            hint='start the premap drive inside the premap_start_zone corner zone, or '
                 'check that the fitted walls are the court walls')

    zones = arena.corner_zones_ccw
    i = zones.index(arena.premap_start_zone)
    next_is_long = (j % 2 == 0) == u_long
    first_is_long = arena.first_wall == 'long'
    if next_is_long != (first_is_long == (i % 2 == 0)):
        raise WallFitError(
            'the fitted court does not match corner_zones_ccw, first_wall and '
            'premap_start_zone',
            premap_start_zone=arena.premap_start_zone, corner_zones_ccw=list(zones),
            first_wall=arena.first_wall,
            next_wall_ccw='long' if next_is_long else 'short',
            hint='check that corner_zones_ccw in arena.yaml is counter-clockwise, that '
                 'first_wall is the kind of wall from zones[0] to zones[1], and that '
                 'premap_start_zone is the zone the premap drive started in')

    # Relabel so index k is corner_zones_ccw[k].
    order = [(j + (k - i)) % 4 for k in range(4)]
    corners = [t_odom_rot.apply(corners_rot[m]) for m in order]
    wall_fits = []
    for k in range(4):
        line = edges_rot[order[k]]
        point = t_odom_rot.apply(line.point)
        direction = corners[(k + 1) % 4] - corners[k]
        direction = direction / np.hypot(*direction)
        wall_fits.append(WallFit(
            point=(float(point[0]), float(point[1])),
            direction=(float(direction[0]), float(direction[1])),
            n_inliers=line.n_inliers, rms_m=line.rms_m, inferred=line.inferred))

    edge_lengths = [float(np.hypot(*(corners[(k + 1) % 4] - corners[k]))) for k in range(4)]
    first_pair = 0.5 * (edge_lengths[0] + edge_lengths[2])
    second_pair = 0.5 * (edge_lengths[1] + edge_lengths[3])
    length, width = (first_pair, second_pair) if first_is_long else (second_pair, first_pair)
    warnings.extend(_check_size('length', length / scale, arena.court_length_m, walls))
    warnings.extend(_check_size('width', width / scale, arena.court_width_m, walls))

    x_axis = corners[1] - corners[0]
    norm = float(np.hypot(*x_axis))
    t_odom_map = Rigid2D(
        cos=float(x_axis[0] / norm), sin=float(x_axis[1] / norm),
        tx=float(corners[0][0]), ty=float(corners[0][1]))
    return CourtFit(
        walls=tuple(wall_fits),
        corners_odom={
            zones[k]: (float(corners[k][0]), float(corners[k][1])) for k in range(4)},
        length_m=length,
        width_m=width,
        scale=scale,
        t_odom_map=t_odom_map,
        warnings=tuple(warnings),
    )


def _wrap_quarter(angle: float) -> float:
    """Wrap an angle to [-pi/4, pi/4): directions that differ by 90 degrees match."""
    q = math.pi / 2
    return (angle + q / 2) % q - q / 2


def _tls_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return centroid, unit direction and rms distance of a total least squares line."""
    centroid = points.mean(axis=0)
    centred = points - centroid
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]])
    rms = float(np.sqrt(np.mean((centred @ normal) ** 2)))
    return centroid, direction, rms


def _ransac_lines(
    points: np.ndarray, walls: WallsConfig, rng: np.random.Generator
) -> list[tuple[float, int]]:
    """Take lines out of the points one by one; return (angle, n_inliers) for each."""
    remaining = points
    lines = []
    threshold = walls.ransac_threshold_m
    for _ in range(MAX_RANSAC_LINES):
        n = len(remaining)
        if n < walls.min_inliers:
            break
        first = remaining[rng.integers(0, n, size=walls.ransac_iterations)]
        second = remaining[rng.integers(0, n, size=walls.ransac_iterations)]
        delta = second - first
        spacing = np.hypot(delta[:, 0], delta[:, 1])
        keep = spacing >= MIN_SAMPLE_SPACING_M
        if not keep.any():
            break
        first, delta, spacing = first[keep], delta[keep], spacing[keep]
        normals = np.stack([-delta[:, 1], delta[:, 0]], axis=1) / spacing[:, None]
        offsets = (first * normals).sum(axis=1)
        counts = np.empty(len(normals), dtype=np.int64)
        for s in range(0, len(normals), RANSAC_CHUNK):
            dist = np.abs(remaining @ normals[s:s + RANSAC_CHUNK].T - offsets[s:s + RANSAC_CHUNK])
            counts[s:s + RANSAC_CHUNK] = (dist <= threshold).sum(axis=0)
        best = int(np.argmax(counts))
        if counts[best] < walls.min_inliers:
            break
        inliers = np.abs(remaining @ normals[best] - offsets[best]) <= threshold
        _, direction, _ = _tls_line(remaining[inliers])
        lines.append((math.atan2(direction[1], direction[0]), int(inliers.sum())))
        remaining = remaining[~inliers]
    if not lines:
        raise WallFitError(
            'no straight wall found in the occupied cells',
            n_points=len(points), min_inliers=walls.min_inliers, hint=_HINT_DRIVE)
    return lines


def _court_axis_angle(lines: list[tuple[float, int]], tol: float) -> float:
    """
    Return the court axis angle in [-pi/4, pi/4) from the RANSAC lines.

    The reference is the line that the most inlier points agree with
    (within ``tol``, modulo 90 degrees), not simply the longest line: a
    skewed copy of a wall can be the single longest line.
    """
    def support(reference: float) -> int:
        return sum(count for angle, count in lines
                   if abs(_wrap_quarter(angle - reference)) <= tol)
    reference = max((angle for angle, _ in lines), key=support)
    total = 0j
    for angle, count in lines:
        if abs(_wrap_quarter(angle - reference)) <= tol:
            total += count * complex(math.cos(4 * angle), math.sin(4 * angle))
    return _wrap_quarter(math.atan2(total.imag, total.real) / 4)


def _bands(values: np.ndarray, walls: WallsConfig) -> list[_Band]:
    """Return the dense bands (at least min_inliers points) along one axis."""
    threshold = walls.ransac_threshold_m
    ordered = np.sort(values)
    centres = np.arange(ordered[0], ordered[-1] + threshold, threshold / 2)
    counts = (np.searchsorted(ordered, centres + threshold, side='right')
              - np.searchsorted(ordered, centres - threshold, side='left'))
    bands: list[_Band] = []
    for k in np.argsort(-counts, kind='stable'):
        if counts[k] < walls.min_inliers:
            break
        if all(abs(centres[k] - band.centre) > 4 * threshold for band in bands):
            lo = np.searchsorted(ordered, centres[k] - threshold, side='left')
            hi = np.searchsorted(ordered, centres[k] + threshold, side='right')
            bands.append(_Band(float(ordered[lo:hi].mean()), int(counts[k])))
    return bands


def _pick_axis(
    values: np.ndarray, start: float, expected: float, corner_m: float, walls: WallsConfig
) -> tuple[_Band | None, _Band | None, float | None]:
    """
    Pick the two walls of one axis, either side of the start.

    Returns (low, high, spacing error).  The start is in a corner zone, so
    a wall pair is only accepted when the start is within ``corner_m`` of
    one of them; clutter seen through the glass wall lies beyond that wall
    and would put the start mid-court.  Without such a pair, one wall is
    taken (the strongest band that leaves the start within ``corner_m``
    of a wall, the other placed ``expected`` away) and the other is
    returned as None, to be inferred; the error is then None.
    """
    bands = _bands(values, walls)
    low = [b for b in bands if b.centre < start]
    high = [b for b in bands if b.centre > start]
    pairs = [(abs(h.centre - lo.centre - expected), -(lo.count + h.count), lo, h)
             for lo in low for h in high]
    near = [p for p in pairs if min(start - p[2].centre, p[3].centre - start) <= corner_m]
    if near:
        error, _, lo, h = min(near, key=lambda p: (p[0], p[1]))
        return lo, h, error
    singles = [b for b in low if min(start - b.centre, b.centre + expected - start) <= corner_m]
    singles += [b for b in high if min(b.centre - start, start - b.centre + expected) <= corner_m]
    if singles:
        best = max(singles, key=lambda b: b.count)
        return (best, None, None) if best.centre < start else (None, best, None)
    # Nothing fits a start in a corner: take the best pair anyway and let
    # the corner check in fit_court report it.
    if pairs:
        error, _, lo, h = min(pairs, key=lambda p: (p[0], p[1]))
        return lo, h, error
    strongest = max(low + high, key=lambda b: b.count, default=None)
    if strongest is None:
        return None, None, None
    return (strongest, None, None) if low else (None, strongest, None)


def _pick_walls(
    rot: np.ndarray, start: np.ndarray, arena: ArenaConfig, walls: WallsConfig
) -> tuple[bool, tuple, tuple]:
    """Choose which court axis is long and the wall bands on each axis."""
    # Odom scale is not known yet: allow scale_error on the zone size.
    corner_m = ((arena.zone_diagonal_m + walls.start_margin_m) * (1.0 + walls.scale_error)
                + walls.ransac_threshold_m)
    options = []
    for u_long in (True, False):
        u_size = arena.court_length_m if u_long else arena.court_width_m
        v_size = arena.court_width_m if u_long else arena.court_length_m
        u_pick = _pick_axis(rot[:, 0], start[0], u_size, corner_m, walls)
        v_pick = _pick_axis(rot[:, 1], start[1], v_size, corner_m, walls)
        # Relative spacing error per axis; an axis with a wall to infer
        # counts as scale_error, the most a found pair may be off by.
        cost = sum(walls.scale_error if pick[2] is None else pick[2] / size
                   for pick, size in ((u_pick, u_size), (v_pick, v_size)))
        options.append((cost, u_long, u_pick, v_pick))
    _, u_long, u_pick, v_pick = min(options, key=lambda o: o[0])

    missing = [name for name, band in zip(
        ('u_low', 'u_high', 'v_low', 'v_high'),
        (u_pick[0], u_pick[1], v_pick[0], v_pick[1])) if band is None]
    if len(missing) >= 2:
        raise WallFitError(
            f'{len(missing)} court walls not found, at most 1 can be inferred',
            n_missing=len(missing), min_inliers=walls.min_inliers, hint=_HINT_DRIVE)
    return u_long, u_pick, v_pick


def _drop_glass_wall(
    arena: ArenaConfig, u_long: bool, start: np.ndarray, picks: tuple, sizes: tuple
) -> tuple:
    """
    Mark the glass wall as missing, so it is inferred and never searched for.

    The glass wall is zones[k] to zones[k + 1]; wall k is of kind
    ``first_wall`` for even k.  Short walls lie across the long axis.  It is
    the wall on the start's side when it ends at the start zone, else the
    far one.  Errors: WallFitError if another wall on its axis is missing.
    """
    k = arena.glass_wall_index()
    if k is None:
        return picks
    kind = arena.first_wall if k % 2 == 0 else ('long' if arena.first_wall == 'short' else 'short')
    axis = 0 if (kind == 'short') == u_long else 1
    lo, hi, _ = picks[axis]
    if lo is None and hi is None:
        raise WallFitError(
            'the wall opposite the glass wall was not found', hint=_HINT_DRIVE)
    touches_start = arena.premap_start_zone in arena.glass_wall
    if lo is None or hi is None:
        # Only one wall on this axis: the glass wall gave no band.  It is the
        # opposite wall if it lies on the side the glass wall is not.
        found = lo if lo is not None else hi
        near_found = abs(start[axis] - found.centre) < sizes[axis] / 2.0
        if near_found == touches_start:
            raise WallFitError(
                'the wall opposite the glass wall was not found', hint=_HINT_DRIVE)
        return picks
    near_lo = start[axis] - lo.centre < hi.centre - start[axis]
    drop_lo = near_lo == touches_start
    new = (None, hi, None) if drop_lo else (lo, None, None)
    return (new, picks[1]) if axis == 0 else (picks[0], new)


def _build_lines(
    rot: np.ndarray,
    start: np.ndarray,
    picks: tuple[tuple, tuple],
    sizes: tuple[float, float],
    walls: WallsConfig,
) -> tuple[list[_Line], list[str]]:
    """Refine the picked walls, infer a missing one; return [u_lo, u_hi, v_lo, v_hi]."""
    warnings: list[str] = []
    # Wall positions on each axis, the missing one placed from the court size.
    positions = []
    for axis in (0, 1):
        lo, hi, _ = picks[axis]
        lo_c = lo.centre if lo is not None else hi.centre - sizes[axis]
        hi_c = hi.centre if hi is not None else lo.centre + sizes[axis]
        if not lo_c < start[axis] < hi_c:
            raise WallFitError(
                'the start is outside the court placed from the walls found',
                hint=_HINT_DRIVE)
        positions.append((lo_c, hi_c))

    threshold = walls.ransac_threshold_m
    lines: list[_Line | None] = []
    # A wall with too few points (a glass wall gives almost none) is
    # inferred like a missing one, as long as it is the only wall missing.
    n_missing = sum(pick is None for axis in (0, 1) for pick in picks[axis][:2])
    for axis in (0, 1):
        other = 1 - axis
        extent_lo = positions[other][0] - threshold
        extent_hi = positions[other][1] + threshold
        in_extent = (rot[:, other] >= extent_lo) & (rot[:, other] <= extent_hi)
        for side in (0, 1):
            if picks[axis][side] is None:
                lines.append(None)
                continue
            centre = positions[axis][side]
            selected = in_extent & (np.abs(rot[:, axis] - centre) <= threshold)
            if selected.sum() < walls.min_inliers and n_missing == 0:
                n_missing = 1
                lines.append(None)
                continue
            if selected.sum() < walls.min_inliers:
                raise WallFitError(
                    'a court wall has too few points between the walls across it',
                    n_points=int(selected.sum()), min_inliers=walls.min_inliers,
                    hint=_HINT_DRIVE)
            point, direction, _ = _tls_line(rot[selected])
            # One more pass, now measuring distance to the fitted line.
            normal = np.array([-direction[1], direction[0]])
            selected = in_extent & (np.abs((rot - point) @ normal) <= threshold)
            point, direction, rms = _tls_line(rot[selected])
            lines.append(_Line(point, direction, int(selected.sum()), rms, False))

    for index, line in enumerate(lines):
        if line is not None:
            continue
        axis, side = divmod(index, 2)
        opposite = lines[2 * axis + 1 - side]
        normal = np.array([-opposite.direction[1], opposite.direction[0]])
        if (start - opposite.point) @ normal < 0:
            normal = -normal
        lines[index] = _Line(
            opposite.point + normal * sizes[axis], opposite.direction, 0, 0.0, True)
        names = ('u low', 'u high', 'v low', 'v high')
        warnings.append(
            f'court wall {names[index]} not found; placed {sizes[axis]:.3f} m from the '
            'opposite wall')
    return lines, warnings


def _check_angles(lines: list[_Line], tol: float) -> None:
    """Raise WallFitError unless the seen walls are parallel or square within tol."""
    seen = [line for line in lines if not line.inferred]
    for a in range(len(seen)):
        for b in range(a + 1, len(seen)):
            da, db = seen[a].direction, seen[b].direction
            angle = math.atan2(da[0] * db[1] - da[1] * db[0], float(da @ db))
            off = abs(_wrap_quarter(angle))
            if off > tol:
                raise WallFitError(
                    'the fitted walls are not parallel or square to each other',
                    off_deg=round(math.degrees(off), 2),
                    angle_tolerance_deg=round(math.degrees(tol), 2),
                    hint='an obstacle against a wall may have pulled the fit; check the '
                         'premap, or raise walls.angle_tolerance_deg')


def _intersect(a: _Line, b: _Line) -> np.ndarray:
    """Return the intersection of two lines that are not parallel."""
    matrix = np.column_stack([a.direction, -b.direction])
    t, _ = np.linalg.solve(matrix, b.point - a.point)
    return a.point + t * a.direction


def _check_scale(scale: float, walls: WallsConfig) -> list[str]:
    """Return a warning for a small scale error; raise WallFitError for a large one."""
    off = scale - 1.0
    if abs(off) > walls.scale_error:
        raise WallFitError(
            'the fitted court is not the size in arena.yaml, even allowing for odom scale',
            scale=round(scale, 4), scale_error=walls.scale_error,
            hint='check the court size in arena.yaml, and that the fitted walls are the '
                 'court walls')
    if abs(off) > walls.scale_warn:
        return [f'odom distance scale {scale:.4f}: the map is scaled by {1.0 / scale:.4f}']
    return []


def _check_size(name: str, fitted: float, expected: float, walls: WallsConfig) -> list[str]:
    """
    Return a warning for a small size mismatch; raise WallFitError for a large one.

    ``fitted`` is already divided by the scale.
    """
    diff = fitted - expected
    if abs(diff) > walls.size_error_m:
        raise WallFitError(
            f'the fitted court {name} does not match arena.yaml after scaling',
            scaled_m=round(fitted, 3), expected_m=expected,
            size_error_m=walls.size_error_m,
            hint='odom drift during the premap drive is the usual cause: drive more '
                 'slowly, or check the court size in arena.yaml')
    if abs(diff) > walls.size_warn_m:
        return [f'fitted court {name} after scaling {fitted:.3f} m differs from '
                f'arena.yaml {expected} m by {diff:+.3f} m']
    return []
