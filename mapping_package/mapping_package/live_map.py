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
The live map: the prior map, corrected from the camera during the run.

The prior map (``prior_map.py``, published by nav2_map_server on
``/prior_map``) is the starting point: it is in the court frame, closed by
its walls.  Every occupied blob inside the court becomes a *box*, the
smallest rectangle around the blob.  While the car drives, each camera frame
is put in the ``map`` frame with the pose from Localisation and integrated
into an *evidence* grid that holds camera data only.  ``update`` then
corrects the boxes from that evidence:

- every box is searched for near where the prior map has it (up to
  ``box_search_m`` away and ``box_search_deg`` turned) and its sides are
  fitted to the faces the camera saw; a side never seen stays where the
  prior map has it;
- a box whose cells are seen as free floor, and that is found nowhere near,
  is dropped;
- solid blobs of camera evidence that no box explains, away from the walls,
  are added as new rectangular obstacles;
- everything outside the court, and the walls, stays as in the prior map.

The map that is published is redrawn from these rectangles, so smear in the
evidence never reaches Navigation.  The pose comes from Localisation, so
there is no odom drift to undo here, but the map is only as good as that pose.

Pure Python, numpy and scipy, no ROS.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from mapping_package.cloud import process_cloud
from mapping_package.config import ArenaConfig, MappingConfig
from mapping_package.geometry import matrix_from_transform
from mapping_package.grid import LogOddsGrid
from mapping_package.premap import OCCUPANCY_FREE, OCCUPANCY_OCCUPIED, OCCUPANCY_UNKNOWN
from mapping_package.prior_map import PriorMap
import numpy as np
from scipy import ndimage

# Box states, as reported.
UNSEEN = 'unseen'          # not enough camera data near it: kept as in the prior map
CONFIRMED = 'confirmed'    # seen where the prior map has it
MOVED = 'adjusted'         # seen near there: moved, turned or resized to fit
MISSING = 'missing'        # free floor where it was, not found near: dropped

# Ids of new obstacles start here, clear of the prior map's boxes.
NEW_ID_START = 1000
# Angle step of the smallest-rectangle search for new obstacles, degrees.
_RECT_STEP_DEG = 3.0
# Width of the band just outside a box whose occupied cells count against a pose, cells.
_RING_CELLS = 2
# A refined box this close to the prior one in centre and size counts as confirmed, metres.
_SAME_M = 0.03
# Fewest occupied cells near a box before its sides are fitted.
_FACE_MIN_CELLS = 4
# Cells along an axis spanning less than this fraction of the prior size are one face.
_ONE_FACE_FRACTION = 0.4
# A side moves inward only when this fraction of the strip it leaves is seen free.
_SHRINK_FREE_FRACTION = 0.5


@dataclasses.dataclass(frozen=True)
class Box:
    """
    A rectangular obstacle in the map frame, metres and degrees.

    ``size_m`` is (along its own x, along its own y); ``rotation_deg`` is
    anticlockwise from the map x axis.
    """

    id: int  # noqa: A003
    label: str
    centre_m: tuple[float, float]
    size_m: tuple[float, float]
    rotation_deg: float

    def polygon(self) -> np.ndarray:
        """Return the four corners, (4, 2), anticlockwise."""
        hw, hd = self.size_m[0] / 2.0, self.size_m[1] / 2.0
        local = np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]])
        a = math.radians(self.rotation_deg)
        rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return local @ rotation.T + np.array(self.centre_m)


@dataclasses.dataclass(frozen=True)
class BoxState:
    """
    One prior map box as the live map currently has it.

    Fields
        prior:     the box as found in the prior map.
        current:   the box where the live map puts it now.
        status:    UNSEEN, CONFIRMED, MOVED or MISSING.
        n_seen:    occupied evidence cells inside ``current``.
        free_frac: fraction of the prior outline's cells seen free.
    """

    prior: Box
    current: Box
    status: str
    n_seen: int
    free_frac: float

    @property
    def shift_m(self) -> float:
        """Distance from the prior centre to the current centre."""
        return math.hypot(self.current.centre_m[0] - self.prior.centre_m[0],
                          self.current.centre_m[1] - self.prior.centre_m[1])

    @property
    def turn_deg(self) -> float:
        """Turn from the prior rotation to the current one."""
        return self.current.rotation_deg - self.prior.rotation_deg


@dataclasses.dataclass
class _Search:
    """Precomputed cells of one prior box for the pose search."""

    rotations: list[float]            # candidate rotation_deg
    cells: list[np.ndarray]           # per rotation: (K, 2) [iy, ix] at the prior centre
    ring: list[np.ndarray]            # per rotation: cells just outside the outline
    shifts: np.ndarray                # (M, 2) [dy, dx] cell shifts within box_search_m
    current: tuple[int, int] = (0, 0)  # (rotation index, shift index) of the current pose


class LiveMap:
    """
    The prior map plus camera evidence (module note).

    Use: ``add_frame`` (or ``add_scan``) for each camera frame, ``update``
    about once a second, then ``prior_map``, ``occupancy`` or ``report``.
    """

    def __init__(self, prior: PriorMap, arena: ArenaConfig, config: MappingConfig) -> None:
        """
        Start from the prior map with no camera evidence.

        Inputs:  the prior map (court frame, as ``prior_map.py`` makes it or
                 as received on ``/prior_map``), arena.yaml, mapping.yaml.
        """
        self._prior = prior
        self._config = config
        self._live = config.live_map
        res = float(prior.resolution_m)
        ny, nx = prior.values.shape
        n = max(nx, ny)
        # A square evidence grid whose cell (0, 0) is the prior map's, so cells
        # line up one to one (half_size half a cell under n * res / 2 so the
        # grid's own rounding gives exactly n).
        x0, y0 = prior.origin_xy
        self._evidence = LogOddsGrid(
            resolution_m=res, half_size_m=(n - 0.5) * res / 2.0,
            p_hit=config.grid.p_hit, p_miss=config.grid.p_miss,
            p_min=config.grid.p_min, p_max=config.grid.p_max,
            center_xy=(x0 + n * res / 2.0, y0 + n * res / 2.0))
        assert self._evidence.size == n
        self._shape = (ny, nx)
        xs = x0 + (np.arange(n) + 0.5) * res
        ys = y0 + (np.arange(n) + 0.5) * res
        self._px, self._py = np.meshgrid(xs, ys)
        first_long = arena.first_wall == 'long'
        cx = arena.court_length_m if first_long else arena.court_width_m
        cy = arena.court_width_m if first_long else arena.court_length_m
        inset = np.minimum.reduce([self._px, cx - self._px, self._py, cy - self._py])
        self._court = inset >= 0.0
        self._inset = inset
        self._search_area = inset > self._live.wall_band_m
        self._in_court = inset > res
        self._prior_values = np.full((n, n), OCCUPANCY_UNKNOWN, dtype=np.int8)
        self._prior_values[:ny, :nx] = prior.values
        prior_boxes = self._boxes_from_prior()
        self._searches = [self._prepare(ob) for ob in prior_boxes]
        self._boxes = [BoxState(ob, ob, UNSEEN, 0, 0.0) for ob in prior_boxes]
        self._new: list[Box] = []
        self._frames = 0

    def _boxes_from_prior(self) -> list[Box]:
        """
        Return the smallest rectangle around each occupied blob inside the court.

        A blob lying wholly within ``landmarks.wall_exclusion_band_m`` of a
        wall is a bump or smear on the wall, not an obstacle, and is dropped.
        """
        res = self._evidence.resolution_m
        blobs = (self._prior_values == OCCUPANCY_OCCUPIED) & self._court
        labels, n = ndimage.label(blobs, structure=np.ones((3, 3), dtype=bool))
        min_cells = self._config.landmarks.min_obstacle_area_m2 / (res * res)
        band = self._config.landmarks.wall_exclusion_band_m
        boxes = []
        for k in range(1, n + 1):
            iy, ix = np.nonzero(labels == k)
            if len(iy) < min_cells or self._inset[iy, ix].max() <= band:
                continue
            pts = np.stack([self._px[iy, ix], self._py[iy, ix]], 1)
            centre, size, rot = smallest_rectangle(pts, res)
            boxes.append(Box(id=len(boxes) + 1, label=f'box_{len(boxes) + 1}',
                             centre_m=centre, size_m=size, rotation_deg=rot))
        return boxes

    # ------------------------------------------------------------ input

    @property
    def evidence(self) -> LogOddsGrid:
        """The camera-only evidence grid in the map frame."""
        return self._evidence

    @property
    def frames(self) -> int:
        """Number of frames integrated."""
        return self._frames

    def add_frame(
        self,
        xyz_camera: np.ndarray,
        translation: Sequence[float] | np.ndarray,
        quaternion: Sequence[float] | np.ndarray,
    ) -> int:
        """
        Integrate one camera frame.

        Inputs
            xyz_camera: float array (N, 3) in the camera's TF frame, NaN allowed.
            translation, quaternion: ``T_map_camera`` from TF, (x, y, z) and
                        (x, y, z, w).
        Outputs
            The number of obstacle points used.
        Errors
            ValueError for a bad point array or transform.
        """
        matrix = matrix_from_transform(translation, quaternion)
        xyz = np.asarray(xyz_camera, dtype=np.float64)
        if xyz.ndim == 1 and xyz.size == 0:
            xyz = xyz.reshape(0, 3)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f'xyz_camera must have shape (N, 3), got {xyz.shape}')
        with np.errstate(invalid='ignore'):
            levelled = xyz @ matrix[:3, :3].T
        result = process_cloud(levelled, self._config.cloud, self._config.robot.camera_height_m)
        camera = (float(matrix[0, 3]), float(matrix[1, 3]))
        return self.add_scan(camera, result.obstacle_xy + np.array(camera))

    def add_scan(self, camera_xy: tuple[float, float], hits_xy: np.ndarray) -> int:
        """
        Integrate obstacle points already in the map frame.

        Inputs:  the camera position and the obstacle points (N, 2), map frame.
        Outputs: the number of points used (within ``live_map.max_range_m``).
        """
        hits = np.asarray(hits_xy, dtype=np.float64).reshape(-1, 2)
        hits = hits[np.isfinite(hits).all(axis=1)]
        rel = hits - np.asarray(camera_xy, dtype=np.float64)
        d = np.hypot(rel[:, 0], rel[:, 1])
        near = d <= self._live.max_range_m
        # A ray whose hit is beyond the range still shows free floor up to it.
        far = rel[~near] / d[~near, None] * self._live.max_range_m + camera_xy
        hits = hits[near]
        # One ray per hit cell, ending at the cell centre.
        n = self._evidence.size
        ix, iy, inside = self._evidence.world_to_cell(hits)
        flat = np.unique(iy[inside] * n + ix[inside])
        ends = self._evidence.cell_to_world(flat % n, flat // n)
        reach = self._live.max_range_m + self._evidence.resolution_m
        self._evidence.integrate_scan(camera_xy, ends, max_range_m=reach, free_only_xy=far)
        self._frames += 1
        return int(hits.shape[0])

    # ------------------------------------------------------------ update

    def update(self) -> None:
        """Move, confirm or drop each prior box and find new obstacles from the evidence."""
        occ = self._evidence.occupied_mask(self._config.grid.p_occupied)
        free = self._evidence.free_mask(self._config.grid.p_free)
        score = occ.astype(np.int32) - free.astype(np.int32)
        self._boxes = [self._fit(state, search, occ, free, score)
                       for state, search in zip(self._boxes, self._searches)]
        self._new = self._find_new(occ)

    def _prepare(self, ob: Box) -> _Search:
        live, res = self._live, self._evidence.resolution_m
        k = int(round(live.box_search_deg / live.box_step_deg)) if live.box_search_deg > 0 else 0
        rotations = [ob.rotation_deg + i * live.box_step_deg for i in range(-k, k + 1)]
        cells, ring = [], []
        grow = 2.0 * _RING_CELLS * res
        for rot in rotations:
            turned = dataclasses.replace(ob, rotation_deg=rot)
            inside = self._cells_inside(turned.polygon())
            bigger = dataclasses.replace(
                turned, size_m=(ob.size_m[0] + grow, ob.size_m[1] + grow)).polygon()
            outer = self._cells_inside(bigger)
            n = self._px.shape[0]
            keep = ~np.isin(outer[:, 0] * n + outer[:, 1], inside[:, 0] * n + inside[:, 1])
            cells.append(inside)
            ring.append(outer[keep])
        r = int(math.floor(live.box_search_m / res + 1e-9))
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        keep = dy ** 2 + dx ** 2 <= r * r
        shifts = np.stack([dy[keep], dx[keep]], 1)
        order = np.argsort((shifts ** 2).sum(1), kind='stable')   # nearest first
        shifts = shifts[order]
        centre_rot = rotations.index(ob.rotation_deg)
        return _Search(rotations, cells, ring, shifts, current=(centre_rot, 0))

    def _cells_inside(self, outline: np.ndarray) -> np.ndarray:
        """Return the [iy, ix] of every cell whose centre is inside a convex outline."""
        inside = np.ones(self._px.shape, dtype=bool)
        n = len(outline)
        for i in range(n):
            ax, ay = outline[i]
            bx, by = outline[(i + 1) % n]
            inside &= (bx - ax) * (self._py - ay) - (by - ay) * (self._px - ax) >= 0.0
        return np.argwhere(inside)

    def _gather(self, grid: np.ndarray, cells: np.ndarray, shifts: np.ndarray) -> np.ndarray:
        """Sum ``grid`` over ``cells`` moved by each shift; cells off the grid count 0."""
        n = grid.shape[0]
        iy = cells[None, :, 0] + shifts[:, None, 0]
        ix = cells[None, :, 1] + shifts[:, None, 1]
        ok = (iy >= 0) & (iy < n) & (ix >= 0) & (ix < n)
        values = grid[np.clip(iy, 0, n - 1), np.clip(ix, 0, n - 1)]
        return np.where(ok, values, 0).sum(1)

    def _fit(self, state: BoxState, search: _Search, occ: np.ndarray, free: np.ndarray,
             score: np.ndarray) -> BoxState:
        live, res = self._live, self._evidence.resolution_m
        prior = state.prior
        # Score every pose; prefer the nearest pose among equal scores.
        best = (None, -np.inf)
        scores, occs = [], []
        for r_i, cells in enumerate(search.cells):
            o = self._gather(occ.astype(np.int32), cells, search.shifts)
            # Occupied inside and free outside the outline both support a pose.
            s = (self._gather(score, cells, search.shifts)
                 - self._gather(occ.astype(np.int32), search.ring[r_i], search.shifts))
            scores.append(s)
            occs.append(o)
            turn = abs(r_i - (len(search.cells) - 1) / 2.0)
            key = s * 1000.0 - (search.shifts ** 2).sum(1) - turn
            j = int(np.argmax(key))
            if key[j] > best[1]:
                best = ((r_i, j), key[j])
        cur_r, cur_j = search.current
        cur_score = scores[cur_r][cur_j]
        (b_r, b_j), _ = best
        if (occs[b_r][b_j] >= live.box_min_cells
                and scores[b_r][b_j] >= cur_score + live.box_switch_cells):
            search.current = (b_r, b_j)
        # A small move or turn is pose noise: keep the box as in the prior map.
        centre_r = search.rotations.index(prior.rotation_deg)
        cur_r, cur_j = search.current
        shift_m = float(np.hypot(*search.shifts[cur_j])) * res
        turn = abs(search.rotations[cur_r] - prior.rotation_deg)
        if shift_m <= live.box_keep_m + 1e-9 and turn <= live.box_keep_deg + 1e-9:
            search.current = (centre_r, 0)
        cur_r, cur_j = search.current

        dy, dx = search.shifts[cur_j]
        current = dataclasses.replace(
            prior,
            centre_m=(prior.centre_m[0] + dx * res, prior.centre_m[1] + dy * res),
            rotation_deg=search.rotations[cur_r])
        n_seen = int(occs[cur_r][cur_j])
        # The prior outline: how much of it is seen free.
        prior_cells = search.cells[centre_r]
        n_free = int(free[prior_cells[:, 0], prior_cells[:, 1]].sum())
        free_frac = n_free / max(len(prior_cells), 1)

        if n_seen >= live.box_min_cells:
            current = self._refine(current, occ, free)
            moved = math.hypot(current.centre_m[0] - prior.centre_m[0],
                               current.centre_m[1] - prior.centre_m[1])
            resized = max(abs(a - b) for a, b in zip(current.size_m, prior.size_m))
            same = (moved <= _SAME_M and resized <= _SAME_M
                    and current.rotation_deg == prior.rotation_deg)
            status = CONFIRMED if same else MOVED
        elif free_frac >= live.missing_free_fraction:
            status = MISSING
        else:
            status = UNSEEN
        return BoxState(prior, current, status, n_seen, round(free_frac, 3))

    def _refine(self, ob: Box, occ: np.ndarray, free: np.ndarray) -> Box:
        """
        Fit the box's sides to the faces the camera saw, keeping its turn.

        The occupied cells near the box (inside it, or up to
        ``new_clearance_m`` outside) give its extent along each of its own
        axes, from the 10th to the 90th percentile (robust to smear).  When
        the cells along an axis are only one face thick, only that face was
        seen and the other side stays put.  A side only moves inward
        when the strip it leaves is mostly seen free, so a side the camera
        never saw stays as in the prior map, which is safe for avoidance.
        """
        res = self._evidence.resolution_m
        grow = 2.0 * self._live.new_clearance_m
        near = self._cells_inside(dataclasses.replace(
            ob, size_m=(ob.size_m[0] + grow, ob.size_m[1] + grow)).polygon())
        near = near[self._in_court[near[:, 0], near[:, 1]]]     # never the wall itself
        a = math.radians(ob.rotation_deg)
        c, s = math.cos(a), math.sin(a)
        x = self._px[near[:, 0], near[:, 1]] - ob.centre_m[0]
        y = self._py[near[:, 0], near[:, 1]] - ob.centre_m[1]
        u, v = x * c + y * s, -x * s + y * c
        is_occ = occ[near[:, 0], near[:, 1]]
        is_free = free[near[:, 0], near[:, 1]]
        if is_occ.sum() < _FACE_MIN_CELLS:
            return ob
        bounds = []
        for along, size in ((u, ob.size_m[0]), (v, ob.size_m[1])):
            h = size / 2.0
            lo = float(np.percentile(along[is_occ], 10)) - res / 2.0
            hi = float(np.percentile(along[is_occ], 90)) + res / 2.0
            if hi - lo < _ONE_FACE_FRACTION * size:
                # One face seen: it is the side the cells are nearer.
                if abs(lo + h) < abs(hi - h):
                    hi = max(h, hi)
                else:
                    lo = min(-h, lo)
            bounds.append([lo, hi, h])
        # Inward moves need the strip left behind to be seen free.
        for axis in (0, 1):
            lo, hi, h = bounds[axis]
            along = u if axis == 0 else v
            other = v if axis == 0 else u
            o_lo, o_hi = bounds[1 - axis][0], bounds[1 - axis][1]
            across = (other >= o_lo) & (other <= o_hi)
            if lo > -h:
                strip = across & (along >= -h) & (along < lo)
                if strip.sum() and is_free[strip].mean() < _SHRINK_FREE_FRACTION:
                    bounds[axis][0] = -h
            if hi < h:
                strip = across & (along > hi) & (along <= h)
                if strip.sum() and is_free[strip].mean() < _SHRINK_FREE_FRACTION:
                    bounds[axis][1] = h
        (u0, u1, _), (v0, v1, _) = bounds
        uc, vc = (u0 + u1) / 2.0, (v0 + v1) / 2.0
        centre = (ob.centre_m[0] + uc * c - vc * s, ob.centre_m[1] + uc * s + vc * c)
        return dataclasses.replace(
            ob, centre_m=(round(centre[0], 4), round(centre[1], 4)),
            size_m=(round(u1 - u0, 4), round(v1 - v0, 4)))

    def _find_new(self, occ: np.ndarray) -> list[Box]:
        live, res = self._live, self._evidence.resolution_m
        explained = np.zeros_like(occ)
        for state in self._boxes:
            if state.status != MISSING:
                cells = self._cells_inside(state.current.polygon())
                explained[cells[:, 0], cells[:, 1]] = True
        grow = int(math.ceil(live.new_clearance_m / res))
        if grow > 0:
            explained = ndimage.binary_dilation(explained, iterations=grow)
        candidates = occ & self._search_area & ~explained
        labels, n = ndimage.label(candidates, structure=np.ones((3, 3), dtype=bool))
        found = []
        min_cells = live.new_min_area_m2 / (res * res)
        for k in range(1, n + 1):
            iy, ix = np.nonzero(labels == k)
            if len(iy) < min_cells:
                continue
            pts = np.stack([self._px[iy, ix], self._py[iy, ix]], 1)
            centre, size, rot = smallest_rectangle(pts, res)
            found.append(Box(
                id=NEW_ID_START + len(found), label=f'new_{len(found) + 1}',
                centre_m=centre, size_m=size, rotation_deg=rot))
        return found

    # ------------------------------------------------------------ output

    @property
    def boxes(self) -> list[BoxState]:
        """The prior map's boxes as the live map has them."""
        return list(self._boxes)

    @property
    def new_obstacles(self) -> list[Box]:
        """Obstacles seen by the camera that the prior map does not have."""
        return list(self._new)

    def obstacles(self) -> list[Box]:
        """Return every obstacle in the live map: kept prior boxes, then new ones."""
        return [b.current for b in self._boxes if b.status != MISSING] + self._new

    def occupancy(self) -> np.ndarray:
        """
        Return the live map as int8 [iy, ix] in the prior map's layout.

        Outside the court (the walls included) the prior map is kept.  Inside,
        the floor is free where the prior map or the camera saw it and
        unknown elsewhere, with every obstacle prior occupied.
        """
        values = self._prior_values.copy()
        inside = self._court
        seen_free = self._evidence.free_mask(self._config.grid.p_free)
        floor = inside & ((values != OCCUPANCY_UNKNOWN) | seen_free)
        values[inside] = OCCUPANCY_UNKNOWN
        values[floor] = OCCUPANCY_FREE
        for ob in self.obstacles():
            cells = self._cells_inside(ob.polygon())
            cells = cells[inside[cells[:, 0], cells[:, 1]]]
            values[cells[:, 0], cells[:, 1]] = OCCUPANCY_OCCUPIED
        ny, nx = self._shape
        return values[:ny, :nx]

    def prior_map(self) -> PriorMap:
        """Return the live map as a PriorMap, to save with ``save_prior_map``."""
        return PriorMap(values=self.occupancy(), resolution_m=self._prior.resolution_m,
                        origin_xy=self._prior.origin_xy)

    def report(self) -> dict:
        """Return what changed from the prior map, as plain data."""
        def pose(ob: Box) -> dict:
            return {'centre_m': [round(ob.centre_m[0], 3), round(ob.centre_m[1], 3)],
                    'size_m': [round(ob.size_m[0], 3), round(ob.size_m[1], 3)],
                    'rotation_deg': round(ob.rotation_deg, 1)}
        return {
            'frames': self._frames,
            'boxes': [{'id': b.prior.id, 'label': b.prior.label, 'status': b.status,
                       'shift_m': round(b.shift_m, 3), 'turn_deg': round(b.turn_deg, 1),
                       'seen_cells': b.n_seen, 'prior_free_fraction': b.free_frac,
                       **pose(b.current)} for b in self._boxes],
            'new_obstacles': [{'id': o.id, 'label': o.label, **pose(o)} for o in self._new],
        }

    def summary(self) -> str:
        """Return one status line: frames and box counts by state."""
        counts = dict.fromkeys((CONFIRMED, MOVED, MISSING, UNSEEN), 0)
        for b in self._boxes:
            counts[b.status] += 1
        return (f'frames {self._frames}, boxes confirmed {counts[CONFIRMED]} '
                f'adjusted {counts[MOVED]} missing {counts[MISSING]} unseen {counts[UNSEEN]}, '
                f'new {len(self._new)}')


def smallest_rectangle(
    points: np.ndarray, cell_m: float
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """
    Return the smallest rectangle around cell centres.

    Inputs:  points (N, 2), the centres of the cells; the cell size (the
             rectangle reaches half a cell past the outer centres).
    Outputs: (centre, (size along its own x, size along its own y),
             rotation_deg in [0, 90)).
    """
    pts = np.asarray(points, dtype=np.float64)
    best = None
    for deg in np.arange(0.0, 90.0, _RECT_STEP_DEG):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        u = pts[:, 0] * c + pts[:, 1] * s
        v = -pts[:, 0] * s + pts[:, 1] * c
        w = u.max() - u.min() + cell_m
        h = v.max() - v.min() + cell_m
        if best is None or w * h < best[0] - 1e-12:
            uc, vc = (u.max() + u.min()) / 2.0, (v.max() + v.min()) / 2.0
            centre = (uc * c - vc * s, uc * s + vc * c)
            best = (w * h, centre, (w, h), float(deg))
    _, centre, size, deg = best
    return (float(centre[0]), float(centre[1])), (float(size[0]), float(size[1])), deg
