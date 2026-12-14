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
Viewpoints: a small set of poses from which the camera sees every obstacle face and wall.

Input is an occupancy grid in the court (map) frame, as ``/map`` from
``live_map_node``: int8 ``[iy, ix]``, 100 occupied, 0 free, -1 unknown.

1. **Obstacles.**  Every 8-connected blob of occupied cells inside the court
   (the walls lie outside it, so they are never obstacles) of at least
   ``landmarks.min_obstacle_area_m2``, and not wholly within
   ``landmarks.wall_exclusion_band_m`` of a wall (a bump or smear on the
   wall), becomes the smallest rectangle around it
   (``live_map.smallest_rectangle``), the same model ``live_map`` uses.
2. **Faces.**  Each rectangle side is cut into ``round(length /
   candidates.face_length_m)`` equal faces (at least one), each with its
   outward normal.  A face whose outside is mostly occupied or outside the
   court (a box flush with a wall or another box) has nothing to look at and
   is dropped.  When ``candidates.wall_face_length_m`` is above 0, the four
   court walls are cut the same way into faces about that long, facing into
   the court (``Face.obstacle`` is ``WALL``); a wall face with a box flush
   against it is dropped the same way.
3. **Candidates.**  Positions on a ``candidates.spacing_m`` lattice anchored
   at the map origin, in free cells, inside the court, at least
   ``robot.radius_m + robot.clearance_margin_m`` from every occupied cell;
   ``candidates.n_headings`` evenly spaced headings each, starting at 0.
   The camera sits at ``robot.camera_x_m``, ``camera_y_m`` from the pose.
4. **Visibility.**  A pose sees a face when three points on it (10 %, 50 %
   and 90 % along) are each within ``visibility.yolo_range_m`` of the
   camera, inside ``hfov_deg / 2 - fov_margin_deg`` of the heading, and in
   clear line of sight (no occupied cell on the grid between the camera and
   a point one cell outside the face; unknown cells do not block), and the
   line of sight to the middle makes at most ``max_incidence_deg`` with the
   face's outward normal.
5. **Cover.**  Greedy set cover: repeatedly take the pose that sees the most
   faces not yet covered (ties: the lowest candidate index, so the result is
   deterministic), until every face that some pose sees is covered.

Faces that no candidate sees are *blind*.  If more than
``candidates.max_blind_fraction`` of the faces are blind, ``plan_viewpoints``
raises ``CoverageError``; otherwise the blind faces are listed in the plan.

Pure Python, numpy and scipy, no ROS.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from mapping_package.config import ArenaConfig, MappingConfig
from mapping_package.errors import CoverageError, DataFileError
from mapping_package.geometry import wrap_angle
from mapping_package.io_utils import load_yaml
from mapping_package.live_map import Box, smallest_rectangle
from mapping_package.premap import OCCUPANCY_FREE, OCCUPANCY_OCCUPIED
import numpy as np
from scipy import ndimage

__all__ = [
    'FACE_SAMPLES',
    'Face',
    'WALL',
    'MapGrid',
    'Viewpoint',
    'ViewpointPlan',
    'candidate_positions',
    'court_size',
    'cut_faces',
    'cut_wall_faces',
    'find_obstacles',
    'greedy_cover',
    'load_static_viewpoints',
    'obstacles_changed',
    'plan_for_arena',
    'plan_viewpoints',
    'visibility_matrix',
]

# Where on a face the visibility test looks, as fractions of its length.
FACE_SAMPLES = (0.1, 0.5, 0.9)
# A face is dropped when more than this fraction of the points just outside
# it are occupied or outside the court.
_MAX_BLOCKED_OUTSIDE = 0.5
# How far outside a face its outside is checked, metres (plus one cell).
_OUTSIDE_GAP_M = 0.10
# ``Face.obstacle`` of a face on a court wall.
WALL = -1
# Output positions are rounded to this many decimals (metres), so repeated
# runs on the same map give bit-identical poses.
_DECIMALS = 6


@dataclasses.dataclass(frozen=True)
class Face:
    """
    One straight piece of an obstacle outline, map frame, metres.

    ``normal`` is the outward unit normal (into the court for a wall face);
    ``obstacle`` is the index of the obstacle in ``ViewpointPlan.obstacles``,
    or ``WALL`` for a face on a court wall.
    """

    obstacle: int
    start: tuple[float, float]
    end: tuple[float, float]
    normal: tuple[float, float]

    @property
    def middle(self) -> tuple[float, float]:
        """The middle of the face."""
        return ((self.start[0] + self.end[0]) / 2.0, (self.start[1] + self.end[1]) / 2.0)

    @property
    def on_wall(self) -> bool:
        """True for a face on a court wall."""
        return self.obstacle == WALL

    @property
    def length_m(self) -> float:
        """Length of the face."""
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])


@dataclasses.dataclass(frozen=True)
class Viewpoint:
    """A chosen pose: base position, heading (yaw, radians) and the faces it sees."""

    x: float
    y: float
    yaw: float
    faces: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class ViewpointPlan:
    """
    The result of ``plan_viewpoints``.

    Fields
        viewpoints:   chosen poses, in the order the greedy cover took them.
        obstacles:    the rectangles found in the grid.
        faces:        every face that needs seeing: obstacle faces, then wall faces.
        blind:        indices of faces no candidate sees.
        n_positions:  candidate positions with enough clearance.
        n_poses:      candidate poses (positions x headings).
    """

    viewpoints: list[Viewpoint]
    obstacles: list[Box]
    faces: list[Face]
    blind: tuple[int, ...]
    n_positions: int
    n_poses: int

    def summary(self) -> str:
        """Return one status line."""
        walls = sum(face.on_wall for face in self.faces)
        return (f'{len(self.viewpoints)} viewpoints for {len(self.faces) - walls} faces on '
                f'{len(self.obstacles)} obstacles and {walls} wall faces '
                f'({len(self.blind)} blind), '
                f'{self.n_positions} candidate positions')


# ------------------------------------------------------------------ grid

class MapGrid:
    """An int8 occupancy grid (as on ``/map``) with the court rectangle, and cell lookups."""

    def __init__(self, values: np.ndarray, resolution_m: float,
                 origin_xy: Sequence[float], court_m: Sequence[float]) -> None:
        values = np.asarray(values)
        if values.ndim != 2 or values.size == 0:
            raise ValueError(f'grid values must be a non-empty 2D array, got shape {values.shape}')
        if not (math.isfinite(resolution_m) and resolution_m > 0.0):
            raise ValueError(f'resolution_m must be positive, got {resolution_m!r}')
        self.values = values
        self.res = float(resolution_m)
        self.x0, self.y0 = float(origin_xy[0]), float(origin_xy[1])
        self.cx, self.cy = float(court_m[0]), float(court_m[1])
        ny, nx = values.shape
        self.occupied = values == OCCUPANCY_OCCUPIED
        xs = self.x0 + (np.arange(nx) + 0.5) * self.res
        ys = self.y0 + (np.arange(ny) + 0.5) * self.res
        self.px, self.py = np.meshgrid(xs, ys)

    def inset(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance inside the court from its nearest wall (negative outside)."""
        return np.minimum.reduce([x, self.cx - x, y, self.cy - y])

    def cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (iy, ix, inside_grid) for points (..., 2); outside points get 0, 0."""
        ix = np.floor((xy[..., 0] - self.x0) / self.res).astype(np.int64)
        iy = np.floor((xy[..., 1] - self.y0) / self.res).astype(np.int64)
        ny, nx = self.values.shape
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        return np.where(inside, iy, 0), np.where(inside, ix, 0), inside

    def occupied_at(self, xy: np.ndarray) -> np.ndarray:
        """Return True where a point lies in an occupied cell (outside the grid: False)."""
        iy, ix, inside = self.cells(xy)
        return inside & self.occupied[iy, ix]


def court_size(arena: ArenaConfig) -> tuple[float, float]:
    """Return the court's extent (x, y) in the map frame, as ``prior_map.py`` lays it out."""
    if arena.first_wall == 'long':
        return arena.court_length_m, arena.court_width_m
    return arena.court_width_m, arena.court_length_m


# ------------------------------------------------------------- obstacles

def find_obstacles(grid: MapGrid, min_area_m2: float, wall_band_m: float = 0.0) -> list[Box]:
    """
    Return the smallest rectangle around each occupied blob inside the court.

    A blob lying wholly within ``wall_band_m`` of a wall is a bump or smear
    on the wall, not an obstacle, and is left out.
    """
    inset = grid.inset(grid.px, grid.py)
    blobs = grid.occupied & (inset >= 0.0)
    labels, n = ndimage.label(blobs, structure=np.ones((3, 3), dtype=bool))
    min_cells = min_area_m2 / (grid.res * grid.res)
    boxes = []
    for k in range(1, n + 1):
        iy, ix = np.nonzero(labels == k)
        if len(iy) < min_cells or inset[iy, ix].max() <= wall_band_m:
            continue
        pts = np.stack([grid.px[iy, ix], grid.py[iy, ix]], 1)
        centre, size, rot = smallest_rectangle(pts, grid.res)
        boxes.append(Box(id=len(boxes) + 1, label=f'obstacle_{len(boxes) + 1}',
                         centre_m=centre, size_m=size, rotation_deg=rot))
    return boxes


def cut_faces(grid: MapGrid, boxes: Sequence[Box], face_length_m: float) -> list[Face]:
    """Cut each rectangle side into faces about ``face_length_m`` long; drop covered ones."""
    faces: list[Face] = []
    for k, box in enumerate(boxes):
        corners = box.polygon()                         # anticlockwise
        for i in range(4):
            _cut_side(grid, k, corners[i], corners[(i + 1) % 4], face_length_m, faces)
    return faces


def cut_wall_faces(grid: MapGrid, face_length_m: float) -> list[Face]:
    """
    Cut the four court walls into faces about ``face_length_m`` long, facing into the court.

    The walls are taken clockwise from the origin corner (so each face's
    outward normal points into the court): x = 0, y = court y, x = court x,
    y = 0.  A face with a box flush against it is dropped.  ``face_length_m``
    0 gives no faces.
    """
    faces: list[Face] = []
    if face_length_m <= 0.0:
        return faces
    corners = [np.array(c, dtype=float)
               for c in ((0.0, 0.0), (0.0, grid.cy), (grid.cx, grid.cy), (grid.cx, 0.0))]
    for i in range(4):
        _cut_side(grid, WALL, corners[i], corners[(i + 1) % 4], face_length_m, faces)
    return faces


def _cut_side(grid: MapGrid, obstacle: int, a: np.ndarray, b: np.ndarray,
              face_length_m: float, faces: list[Face]) -> None:
    """Append the faces of side a -> b (outward normal on its right) that have room in front."""
    side = b - a
    length = float(np.hypot(side[0], side[1]))
    if length <= 0.0:
        return
    normal = np.array([side[1], -side[0]]) / length   # right of the side
    offsets = (grid.res, grid.res + _OUTSIDE_GAP_M)
    n = max(1, int(round(length / face_length_m)))
    for j in range(n):
        p, q = a + side * (j / n), a + side * ((j + 1) / n)
        samples = np.array([p + (q - p) * f + normal * d
                            for f in FACE_SAMPLES for d in offsets])
        blocked = (grid.occupied_at(samples)
                   | (grid.inset(samples[:, 0], samples[:, 1]) < 0.0))
        if blocked.mean() > _MAX_BLOCKED_OUTSIDE:
            continue
        faces.append(Face(
            obstacle=obstacle,
            start=(round(float(p[0]), _DECIMALS), round(float(p[1]), _DECIMALS)),
            end=(round(float(q[0]), _DECIMALS), round(float(q[1]), _DECIMALS)),
            normal=(float(normal[0]) + 0.0, float(normal[1]) + 0.0)))  # no -0.0


# ------------------------------------------------------------ candidates

def candidate_positions(grid: MapGrid, spacing_m: float, clearance_m: float) -> np.ndarray:
    """
    Return candidate base positions (N, 2), rows sorted by y then x.

    Lattice points ``k * spacing_m`` in free cells, inside the court by at
    least ``clearance_m``, and at least ``clearance_m`` from every occupied
    cell (cell edge, measured from the centre of the position's cell).
    """
    if grid.occupied.any():
        distance = ndimage.distance_transform_edt(~grid.occupied) * grid.res - 0.5 * grid.res
    else:
        distance = np.full(grid.occupied.shape, np.inf)
    ny, nx = grid.values.shape
    lo_x, hi_x = grid.x0, grid.x0 + nx * grid.res
    lo_y, hi_y = grid.y0, grid.y0 + ny * grid.res
    kx = np.arange(math.ceil(lo_x / spacing_m), math.floor(hi_x / spacing_m) + 1)
    ky = np.arange(math.ceil(lo_y / spacing_m), math.floor(hi_y / spacing_m) + 1)
    gx, gy = np.meshgrid(np.round(kx * spacing_m, _DECIMALS), np.round(ky * spacing_m, _DECIMALS))
    xy = np.stack([gx.ravel(), gy.ravel()], 1)
    iy, ix, inside = grid.cells(xy)
    ok = (inside
          & (grid.values[iy, ix] == OCCUPANCY_FREE)
          & (distance[iy, ix] >= clearance_m)
          & (grid.inset(xy[:, 0], xy[:, 1]) >= clearance_m))
    return xy[ok]


# ------------------------------------------------------------ visibility

def visibility_matrix(
    grid: MapGrid, positions: np.ndarray, headings: np.ndarray, faces: Sequence[Face],
    config: MappingConfig,
) -> np.ndarray:
    """
    Return a bool array (len(positions) * len(headings), len(faces)).

    Row ``p * len(headings) + h`` is position ``p`` at heading ``h``.
    """
    vis, robot = config.visibility, config.robot
    n_pos, n_head = len(positions), len(headings)
    seen = np.zeros((n_pos * n_head, len(faces)), dtype=bool)
    if n_pos == 0 or not faces:
        return seen
    # Camera position for every pose; poses sharing a camera point share the
    # range, incidence and line-of-sight tests.
    cos_h, sin_h = np.cos(headings), np.sin(headings)
    cam_dx = robot.camera_x_m * cos_h - robot.camera_y_m * sin_h
    cam_dy = robot.camera_x_m * sin_h + robot.camera_y_m * cos_h
    cams = np.stack([(positions[:, 0:1] + cam_dx[None, :]).ravel(),
                     (positions[:, 1:2] + cam_dy[None, :]).ravel()], 1)
    cams, which = np.unique(np.round(cams, _DECIMALS), axis=0, return_inverse=True)
    which = np.asarray(which).ravel()
    pose_heading = np.tile(headings, n_pos)

    half_view = math.radians(vis.hfov_deg / 2.0 - vis.fov_margin_deg)
    cos_incidence = math.cos(math.radians(vis.max_incidence_deg))
    for f, face in enumerate(faces):
        start, end = np.array(face.start), np.array(face.end)
        normal = np.array(face.normal)
        points = np.array([start + (end - start) * t for t in FACE_SAMPLES])   # (3, 2)
        middle = points[1]
        to_cam = cams - middle
        dist = np.hypot(to_cam[:, 0], to_cam[:, 1])
        with np.errstate(invalid='ignore', divide='ignore'):
            cos_in = (to_cam @ normal) / dist
        ok = dist > 0.0
        ok[ok] &= cos_in[ok] >= cos_incidence - 1e-9
        for point in points:
            d = cams[ok] - point
            ok[ok] &= np.hypot(d[:, 0], d[:, 1]) <= vis.yolo_range_m
        for point in points:
            idx = np.nonzero(ok)[0]
            if len(idx) == 0:
                break
            ok[idx] = _clear_lines(grid, cams[idx], point + normal * grid.res)
        if not ok.any():
            continue
        # Field of view, per pose.
        pose_ok = ok[which]
        rows = np.nonzero(pose_ok)[0]
        cam_xy = cams[which[rows]]
        in_view = np.ones(len(rows), dtype=bool)
        for point in points:
            bearing = np.arctan2(point[1] - cam_xy[:, 1], point[0] - cam_xy[:, 0])
            off = np.abs(wrap_angle(bearing - pose_heading[rows]))
            in_view &= off <= half_view + 1e-9
        seen[rows[in_view], f] = True
    return seen


def _clear_lines(grid: MapGrid, cams: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return True for each camera with no occupied cell on the segment to ``target``."""
    step = grid.res / 2.0
    delta = target[None, :] - cams
    length = np.hypot(delta[:, 0], delta[:, 1])
    n = int(math.ceil(float(length.max()) / step)) + 1
    t = np.arange(n) * step                                  # distance along each ray
    frac = t[None, :] / np.maximum(length[:, None], 1e-12)
    valid = frac <= 1.0
    pts = cams[:, None, :] + delta[:, None, :] * np.minimum(frac, 1.0)[:, :, None]
    blocked = grid.occupied_at(pts) & valid
    return ~blocked.any(axis=1)


# ----------------------------------------------------------------- cover

def greedy_cover(seen: np.ndarray, first: Sequence[int] = ()) -> list[int]:
    """
    Return row indices that together cover every column any row covers.

    The rows in ``first`` are taken first, in order, each only if it still
    covers an uncovered column.  Then each step takes the row covering the
    most uncovered columns; ties go to the lowest index.
    """
    seen = np.asarray(seen, dtype=bool)
    uncovered = seen.any(axis=0)
    chosen = []
    for row in first:
        if (seen[row] & uncovered).any():
            chosen.append(int(row))
            uncovered &= ~seen[row]
    while uncovered.any():
        gains = seen[:, uncovered].sum(axis=1)
        best = int(np.argmax(gains))
        chosen.append(best)
        uncovered &= ~seen[best]
    return chosen


# ------------------------------------------------------------------ plan

def plan_viewpoints(
    values: np.ndarray, resolution_m: float, origin_xy: Sequence[float],
    court_m: Sequence[float], config: MappingConfig,
    keep: Sequence[Sequence[float]] = (),
) -> ViewpointPlan:
    """
    Find obstacle faces in the grid and a small set of poses that sees them (module note).

    Inputs:  the grid (int8 [iy, ix], 100 / 0 / -1, row 0 at the lowest y),
             cell size, map position of the lower left corner of cell (0, 0),
             the court extent (x, y) from ``court_size``, mapping.yaml, and
             ``keep``: poses (x, y, yaw) of an earlier plan, kept first
             (unchanged) wherever they are still candidates that see a face
             not yet covered, so a replan moves as few poses as it can.
    Outputs: a ViewpointPlan.  No obstacles and ``wall_face_length_m`` 0
             give no faces and no viewpoints.
    Raises:  CoverageError when faces exist but more than
             ``candidates.max_blind_fraction`` of them are seen from nowhere
             (including when no candidate position has enough clearance).
             ValueError for a malformed grid.
    """
    cand = config.candidates
    grid = MapGrid(values, resolution_m, origin_xy, court_m)
    boxes = find_obstacles(grid, config.landmarks.min_obstacle_area_m2,
                           config.landmarks.wall_exclusion_band_m)
    faces = cut_faces(grid, boxes, cand.face_length_m)
    faces += cut_wall_faces(grid, cand.wall_face_length_m)
    clearance = config.robot.radius_m + config.robot.clearance_margin_m
    positions = candidate_positions(grid, cand.spacing_m, clearance)
    headings = np.array([wrap_angle(2.0 * math.pi * h / cand.n_headings)
                         for h in range(cand.n_headings)])
    seen = visibility_matrix(grid, positions, headings, faces, config)
    blind = tuple(int(i) for i in np.nonzero(~seen.any(axis=0))[0])
    if faces and len(blind) > cand.max_blind_fraction * len(faces):
        raise CoverageError(
            f'{len(blind)} of {len(faces)} faces cannot be seen from any '
            'candidate viewpoint',
            hint=('check robot.radius_m and clearance_margin_m (gaps between obstacles '
                  'narrower than the car hide faces), visibility.yolo_range_m, or raise '
                  'candidates.max_blind_fraction'),
            step='viewpoints', positions=len(positions),
            max_blind_fraction=cand.max_blind_fraction,
            blind_obstacles=sorted({faces[i].obstacle for i in blind if not faces[i].on_wall}),
            blind_wall_faces=sum(faces[i].on_wall for i in blind))
    first = _rows_of(keep, positions, headings)
    viewpoints = []
    for row in greedy_cover(seen, first):
        p, h = divmod(row, cand.n_headings)
        viewpoints.append(Viewpoint(
            x=float(positions[p, 0]), y=float(positions[p, 1]), yaw=float(headings[h]),
            faces=tuple(int(i) for i in np.nonzero(seen[row])[0])))
    return ViewpointPlan(viewpoints=viewpoints, obstacles=boxes, faces=faces, blind=blind,
                         n_positions=len(positions), n_poses=len(positions) * len(headings))


def _rows_of(poses: Sequence[Sequence[float]], positions: np.ndarray,
             headings: np.ndarray) -> list[int]:
    """Return the candidate rows equal to each pose (to 1 mm and 0.001 rad); others are skipped."""
    rows = []
    for x, y, yaw in poses:
        p = np.nonzero((np.abs(positions[:, 0] - x) < 1e-3)
                       & (np.abs(positions[:, 1] - y) < 1e-3))[0]
        h = np.nonzero(np.abs(wrap_angle(headings - yaw)) < 1e-3)[0]
        if len(p) and len(h):
            rows.append(int(p[0]) * len(headings) + int(h[0]))
    return rows


def obstacles_changed(old: Sequence[Box], new: Sequence[Box], shift_m: float) -> bool:
    """
    Return True when the obstacle set changed enough to replan.

    Changed means a different number of obstacles, or an obstacle with no
    counterpart in the other set whose centre and size are both within
    ``shift_m`` (each centre is matched to the nearest one).
    """
    if len(old) != len(new):
        return True
    for a in new:
        match = min(old, key=lambda b: math.hypot(b.centre_m[0] - a.centre_m[0],
                                                  b.centre_m[1] - a.centre_m[1]))
        moved = math.hypot(match.centre_m[0] - a.centre_m[0], match.centre_m[1] - a.centre_m[1])
        resized = max(abs(sorted(match.size_m)[i] - sorted(a.size_m)[i]) for i in (0, 1))
        if moved > shift_m or resized > shift_m:
            return True
    return False


def plan_for_arena(
    values: np.ndarray, resolution_m: float, origin_xy: Sequence[float],
    arena: ArenaConfig, config: MappingConfig, keep: Sequence[Sequence[float]] = (),
) -> ViewpointPlan:
    """Run ``plan_viewpoints`` with the court extent from arena.yaml."""
    return plan_viewpoints(values, resolution_m, origin_xy, court_size(arena), config, keep)


# ----------------------------------------------------------- static list

def load_static_viewpoints(
    path: str, court_m: Sequence[float] | None = None,
) -> tuple[tuple[float, float, float], ...]:
    """
    Read a fixed viewpoint list (``config/viewpoints.yaml``).

    Inputs:  the file path, and optionally the court extent (x, y) from
             ``court_size``; when given, every position must lie inside it.
    Outputs: the poses (x, y, yaw) in file order, yaw wrapped to [-pi, pi].
    Raises:  DataFileError if the file is missing or unreadable, has no
             ``viewpoints`` list, or an entry is not ``{x, y, yaw}`` with
             finite numbers inside the court.
    """
    data = load_yaml(path)
    entries = data.get('viewpoints') if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise DataFileError('the file has no viewpoints list',
                            hint='expected "viewpoints:" then "- {x: .., y: .., yaw: ..}" '
                                 'entries',
                            file=path)
    poses = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {'x', 'y', 'yaw'}:
            raise DataFileError(f'viewpoint {i} must have exactly the keys x, y, yaw',
                                hint='each entry is {x: metres, y: metres, yaw: radians}',
                                file=path, entry=entry)
        try:
            x, y, yaw = (float(entry[k]) for k in ('x', 'y', 'yaw'))
        except (TypeError, ValueError):
            x = y = yaw = math.nan
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise DataFileError(f'viewpoint {i} has a value that is not a finite number',
                                hint='x and y in metres, yaw in radians', file=path, entry=entry)
        if court_m is not None and not (0.0 <= x <= court_m[0] and 0.0 <= y <= court_m[1]):
            raise DataFileError(f'viewpoint {i} lies outside the court',
                                hint='the list is in the map frame, origin at the court corner; '
                                     'check arena.yaml matches the map it was made from',
                                file=path, entry=entry, court_m=list(court_m))
        poses.append((x, y, float(wrap_angle(yaw))))
    return tuple(poses)
