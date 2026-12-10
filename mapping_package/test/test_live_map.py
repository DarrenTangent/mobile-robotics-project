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

"""Tests for live_map.py: the prior map corrected from simulated camera scans."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from mapping_package.config import load_arena_config, load_mapping_config
from mapping_package.live_map import (
    Box, CONFIRMED, LiveMap, MISSING, MOVED, smallest_rectangle, UNSEEN)
from mapping_package.premap import OCCUPANCY_FREE, OCCUPANCY_OCCUPIED, OCCUPANCY_UNKNOWN
from mapping_package.prior_map import PriorMap
import numpy as np
import pytest

CONFIG = Path(__file__).resolve().parent.parent / 'config'
ARENA = load_arena_config(CONFIG / 'arena.yaml')
CX, CY = ARENA.court_width_m, ARENA.court_length_m      # first wall is the short one
RES = 0.05
MARGIN = 0.5


@pytest.fixture(scope='module')
def config():
    return load_mapping_config(CONFIG / 'mapping.yaml')


def box(i, x, y, w=0.5, d=0.5, rot=0.0):
    return Box(id=i, label=f'box_{i}', centre_m=(x, y), size_m=(w, d), rotation_deg=rot)


def _inside(poly, px, py):
    ok = np.ones(np.shape(px), dtype=bool)
    for i in range(len(poly)):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % len(poly)]
        ok &= (bx - ax) * (py - ay) - (by - ay) * (px - ax) >= 0.0
    return ok


def prior_with(*boxes, unknown=None):
    """Return a prior map like prior_map.py makes: walls closed, floor free, boxes."""
    nx = math.ceil((CX + 2 * MARGIN) / RES)
    ny = math.ceil((CY + 2 * MARGIN) / RES)
    xs = -MARGIN + (np.arange(nx) + 0.5) * RES
    ys = -MARGIN + (np.arange(ny) + 0.5) * RES
    px, py = np.meshgrid(xs, ys)
    inside = (px >= 0) & (px <= CX) & (py >= 0) & (py <= CY)
    values = np.full(px.shape, OCCUPANCY_OCCUPIED, dtype=np.int8)
    values[inside] = OCCUPANCY_FREE
    if unknown is not None:
        values[inside & _inside(unknown, px, py)] = OCCUPANCY_UNKNOWN
    for ob in boxes:
        values[_inside(ob.polygon(), px, py)] = OCCUPANCY_OCCUPIED
    return PriorMap(values=values, resolution_m=RES, origin_xy=(-MARGIN, -MARGIN))


def scan_from(boxes, x, y, n_rays=360, step=0.01, rmax=8.0):
    """Return the first hit of each ray from (x, y) on walls or boxes (no noise)."""
    hits = []
    for a in np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False):
        r = np.arange(0.05, rmax, step)
        px, py = x + r * math.cos(a), y + r * math.sin(a)
        solid = (px <= 0.0) | (px >= CX) | (py <= 0.0) | (py >= CY)
        for ob in boxes:
            solid |= _inside(ob.polygon(), px, py)
        k = np.argmax(solid)
        if solid[k]:
            hits.append((px[k], py[k]))
    return np.array(hits)


# Around a 2.5 x 3 m patch centred on (3.0, 4.5).
VIEWPOINTS = [(1.5, 3.0), (3.0, 3.0), (4.5, 3.0), (1.5, 4.5), (4.5, 4.5),
              (1.5, 6.0), (3.0, 6.0), (4.5, 6.0)]


def drive(live, truth, points=VIEWPOINTS, repeats=3):
    for _ in range(repeats):
        for p in points:
            live.add_scan(p, scan_from(truth, *p))
    live.update()


def test_prior_blobs_become_boxes(config):
    prior = prior_with(box(1, 3.0, 4.5, w=0.5, d=1.0, rot=30.0), box(2, 1.0, 8.0))
    live = LiveMap(prior, ARENA, config)
    found = sorted(live.boxes, key=lambda b: b.prior.centre_m[1])
    assert len(found) == 2
    long_box = found[0].prior
    assert long_box.centre_m == pytest.approx((3.0, 4.5), abs=0.05)
    assert sorted(long_box.size_m) == pytest.approx([0.5, 1.0], abs=0.1)
    assert long_box.rotation_deg % 90 == pytest.approx(30.0, abs=4.0)
    assert all(b.status == UNSEEN for b in live.boxes)


def test_bumps_on_a_wall_are_not_boxes(config):
    strip = box(1, CX - 0.04, 3.0, w=0.08, d=0.6)
    flush = box(2, CX - 0.375, 7.0, w=0.75, d=0.75)
    live = LiveMap(prior_with(strip, box(3, 3.0, 4.5), flush), ARENA, config)
    assert sorted(round(b.prior.centre_m[1], 1) for b in live.boxes) == [4.5, 7.0]
    # The bump is cleared from the map; the wall itself is untouched.
    ix, iy = int((CX - 0.04 + MARGIN) / RES), int((3.0 + MARGIN) / RES)
    assert live.occupancy()[iy, ix] == OCCUPANCY_FREE


def test_without_frames_the_map_is_the_prior_map(config):
    prior = prior_with(box(1, 3.0, 4.5))
    live = LiveMap(prior, ARENA, config)
    live.update()
    values = live.occupancy()
    assert values.shape == prior.values.shape
    # The redrawn box covers the prior blob, and nothing else changes.
    np.testing.assert_array_equal(values == OCCUPANCY_OCCUPIED,
                                  prior.values == OCCUPANCY_OCCUPIED)
    assert live.prior_map().origin_xy == prior.origin_xy


def test_unknown_floor_stays_unknown_until_seen(config):
    patch = np.array([[2.0, 7.5], [4.0, 7.5], [4.0, 8.5], [2.0, 8.5]])
    prior = prior_with(unknown=patch)
    live = LiveMap(prior, ARENA, config)
    assert (live.occupancy() == OCCUPANCY_UNKNOWN).any()
    drive(live, [], points=[(3.0, 6.0), (3.0, 7.0)])
    ix, iy = int((3.0 + MARGIN) / RES), int((8.0 + MARGIN) / RES)
    assert live.occupancy()[iy, ix] == OCCUPANCY_FREE


def test_box_where_it_is_is_confirmed(config):
    prior_box = box(1, 3.0, 4.5)
    live = LiveMap(prior_with(prior_box), ARENA, config)
    drive(live, [prior_box])
    (state,) = live.boxes
    assert state.status == CONFIRMED
    assert state.current.centre_m == pytest.approx(state.prior.centre_m, abs=0.03)
    assert live.new_obstacles == []


def test_moved_box_is_moved_to_where_it_is_seen(config):
    live = LiveMap(prior_with(box(1, 3.0, 4.5)), ARENA, config)
    drive(live, [box(1, 3.25, 4.35)])
    (state,) = live.boxes
    assert state.status == MOVED
    assert state.current.centre_m == pytest.approx((3.25, 4.35), abs=0.06)
    assert state.current.size_m == pytest.approx((0.5, 0.5), abs=0.06)
    assert live.new_obstacles == []


def test_turned_box_is_turned(config):
    live = LiveMap(prior_with(box(1, 3.0, 4.5, w=0.5, d=1.5, rot=30.0)), ARENA, config)
    drive(live, [box(1, 3.0, 4.5, w=0.5, d=1.5, rot=45.0)])
    (state,) = live.boxes
    assert state.status == MOVED
    turn = (state.current.rotation_deg - state.prior.rotation_deg + 45.0) % 90.0 - 45.0
    assert abs(turn) == pytest.approx(15.0, abs=5.0)


def test_smaller_offset_box_is_fitted_to_what_is_seen(config):
    # The prior map has boxes too big (smear) and a little off.
    live = LiveMap(prior_with(box(1, 3.0, 4.5, w=0.6, d=0.6)), ARENA, config)
    drive(live, [box(1, 3.08, 4.45, w=0.36, d=0.4)])
    (state,) = live.boxes
    assert state.status == MOVED
    assert state.current.centre_m == pytest.approx((3.08, 4.45), abs=0.04)
    assert sorted(state.current.size_m) == pytest.approx([0.36, 0.4], abs=0.08)


def test_unseen_side_keeps_the_prior_extent(config):
    # Seen from below only: the far side was never seen, so it stays put.
    prior_box = box(1, 3.0, 4.5)
    live = LiveMap(prior_with(prior_box), ARENA, config)
    drive(live, [box(1, 3.0, 4.45, w=0.5, d=0.4)], points=[(3.0, 3.0)])
    (state,) = live.boxes
    poly = state.current.polygon()
    assert poly[:, 1].max() == pytest.approx(prior_box.polygon()[:, 1].max(), abs=0.06)


def test_removed_box_is_dropped(config):
    live = LiveMap(prior_with(box(1, 3.0, 5.0), box(2, 2.0, 4.0)), ARENA, config)
    drive(live, [box(1, 3.0, 5.0)])
    by_place = {round(b.prior.centre_m[0]): b.status for b in live.boxes}
    assert by_place == {3: CONFIRMED, 2: MISSING}
    assert len(live.obstacles()) == 1


def test_box_not_in_the_prior_map_is_added(config):
    live = LiveMap(prior_with(box(1, 3.0, 4.5)), ARENA, config)
    drive(live, [box(1, 3.0, 4.5), box(9, 2.0, 5.5, w=0.4, d=0.4)])
    (new,) = live.new_obstacles
    assert new.centre_m == pytest.approx((2.0, 5.5), abs=0.1)
    assert new.size_m[0] <= 0.55 and new.size_m[1] <= 0.55
    assert new.id >= 1000
    assert len(live.obstacles()) == 2


def test_outside_the_court_never_changes(config):
    prior = prior_with(box(1, 3.0, 4.5))
    live = LiveMap(prior, ARENA, config)
    drive(live, [box(1, 3.3, 4.5)])
    values = live.occupancy()
    nx, ny = prior.values.shape[1], prior.values.shape[0]
    xs = -MARGIN + (np.arange(nx) + 0.5) * RES
    ys = -MARGIN + (np.arange(ny) + 0.5) * RES
    px, py = np.meshgrid(xs, ys)
    outside = (px < 0) | (px > CX) | (py < 0) | (py > CY)
    np.testing.assert_array_equal(values[outside], prior.values[outside])


def test_hits_beyond_range_still_carve_free_floor(config):
    live = LiveMap(prior_with(), ARENA, config)
    far = (2.0, 0.5 + config.live_map.max_range_m + 1.0)
    live.add_scan((2.0, 0.5), np.array([far]))
    near_cell = live.evidence.world_to_cell(np.array([[2.0, 2.0]]))
    ix, iy = near_cell[0][0], near_cell[1][0]
    assert live.evidence.log_odds[iy, ix] < 0.0
    assert not live.evidence.occupied_mask(config.grid.p_occupied).any()


def test_add_frame_uses_the_map_pose(config):
    live = LiveMap(prior_with(), ARENA, config)
    # Points 1 m ahead of a camera at (2, 1) turned to face +y (camera x is
    # forward), 0.1 m above the camera: an obstacle.
    ys = np.linspace(-0.3, 0.3, 50)
    pts = np.stack([np.full(50, 1.0), ys, np.full(50, 0.1)], 1)
    yaw = math.pi / 2
    q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    used = live.add_frame(pts, (2.0, 1.0, 0.0), q)
    assert used > 0
    occ = live.evidence.occupied_mask(0.6)
    iy, ix = np.nonzero(occ)
    centres = live.evidence.cell_to_world(ix, iy)
    assert np.allclose(centres[:, 1], 2.0, atol=0.06)
    with pytest.raises(ValueError):
        live.add_frame(np.zeros((3, 2)), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def test_report_lists_every_box(config):
    live = LiveMap(prior_with(box(1, 3.0, 5.0), box(2, 2.0, 4.0)), ARENA, config)
    drive(live, [box(1, 3.3, 5.0)])
    report = live.report()
    assert len(report['boxes']) == 2
    assert report['frames'] == live.frames > 0
    assert 'adjusted 1' in live.summary() and 'missing 1' in live.summary()


@pytest.mark.parametrize('rot', [0.0, 30.0, 60.0])
def test_smallest_rectangle(rot):
    ob = dataclasses.replace(box(1, 1.0, 2.0, w=0.6, d=0.3), rotation_deg=rot)
    xs, ys = np.meshgrid(np.arange(0.0, 3.0, 0.01), np.arange(0.0, 4.0, 0.01))
    inside = _inside(ob.polygon(), xs, ys)
    pts = np.stack([xs[inside], ys[inside]], 1)
    centre, size, deg = smallest_rectangle(pts, 0.01)
    assert centre == pytest.approx((1.0, 2.0), abs=0.02)
    assert sorted(size) == pytest.approx([0.3, 0.6], abs=0.04)
    assert 0.0 <= deg < 90.0
