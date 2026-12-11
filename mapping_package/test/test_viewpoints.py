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

"""Tests for viewpoints.py: faces, candidates, visibility and cover on synthetic maps."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from mapping_package.config import load_arena_config, load_mapping_config
from mapping_package.errors import CoverageError, DataFileError
from mapping_package.geometry import wrap_angle
from mapping_package.live_map import Box
from mapping_package.premap import OCCUPANCY_FREE, OCCUPANCY_OCCUPIED, OCCUPANCY_UNKNOWN
from mapping_package.viewpoints import (
    candidate_positions, court_size, cut_faces, cut_wall_faces, find_obstacles, greedy_cover,
    load_static_viewpoints, MapGrid, obstacles_changed, plan_for_arena, plan_viewpoints, WALL)
import numpy as np
import pytest

CONFIG = Path(__file__).resolve().parent.parent / 'config'
ARENA = load_arena_config(CONFIG / 'arena.yaml')
CX, CY = court_size(ARENA)
RES = 0.05
MARGIN = 0.5


@pytest.fixture(scope='module')
def config():
    # The geometry checks below measure from the pose, so the camera sits on it here;
    # test_camera_offset_moves_the_view covers an offset camera.  The box tests
    # leave the walls out; the wall tests below put them back.
    loaded = load_mapping_config(CONFIG / 'mapping.yaml')
    return dataclasses.replace(
        loaded, robot=dataclasses.replace(loaded.robot, camera_x_m=0.0, camera_y_m=0.0),
        candidates=dataclasses.replace(loaded.candidates, wall_face_length_m=0.0))


def with_walls(config, length_m=0.30):
    return dataclasses.replace(
        config, candidates=dataclasses.replace(config.candidates, wall_face_length_m=length_m))


def _inside(poly, px, py):
    ok = np.ones(np.shape(px), dtype=bool)
    for i in range(len(poly)):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % len(poly)]
        ok &= (bx - ax) * (py - ay) - (by - ay) * (px - ax) >= 0.0
    return ok


def court_map(*boxes, unknown=None):
    """Return (values, origin) like prior_map.py makes: walls closed, floor free, boxes."""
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
    return values, (-MARGIN, -MARGIN)


def box(x, y, w=0.6, d=0.6, rot=0.0):
    return Box(id=0, label='b', centre_m=(x, y), size_m=(w, d), rotation_deg=rot)


def plan(config, *boxes, **kw):
    values, origin = court_map(*boxes, **kw)
    return plan_for_arena(values, RES, origin, ARENA, config)


def check_plan(result, values, config):
    """Every face covered, poses in clear free space, each seen face really in view."""
    grid = MapGrid(values, RES, (-MARGIN, -MARGIN), (CX, CY))
    clearance = config.robot.radius_m + config.robot.clearance_margin_m
    occ = np.stack([grid.px[grid.occupied], grid.py[grid.occupied]], 1)
    half_view = math.radians(config.visibility.hfov_deg / 2 - config.visibility.fov_margin_deg)
    covered = set()
    for vp in result.viewpoints:
        iy, ix, inside = grid.cells(np.array([vp.x, vp.y]))
        assert inside and values[iy, ix] == OCCUPANCY_FREE
        assert np.hypot(occ[:, 0] - vp.x, occ[:, 1] - vp.y).min() >= clearance
        assert 0.0 < vp.x < CX and 0.0 < vp.y < CY
        for f in vp.faces:
            mx, my = result.faces[f].middle
            nx, ny = result.faces[f].normal
            bearing = math.atan2(my - vp.y, mx - vp.x)
            assert abs(wrap_angle(bearing - vp.yaw)) <= half_view + 1e-9
            # The camera is on the outer side of the face.
            assert (vp.x - mx) * nx + (vp.y - my) * ny > 0.0
            assert math.hypot(mx - vp.x, my - vp.y) <= config.visibility.yolo_range_m
        covered.update(vp.faces)
    assert covered == set(range(len(result.faces))) - set(result.blind)


# ------------------------------------------------------------------ plan

def test_one_box_every_face_covered(config):
    values, origin = court_map(box(3.0, 5.0))
    result = plan_viewpoints(values, RES, origin, (CX, CY), config)
    assert len(result.obstacles) == 1
    # 0.6 m sides cut into faces about 0.3 m long: 2 per side.
    assert len(result.faces) == 8
    assert result.blind == ()
    assert 1 <= len(result.viewpoints) <= 8
    check_plan(result, values, config)
    # Every viewpoint looks towards the box.
    for vp in result.viewpoints:
        to_box = math.atan2(5.0 - vp.y, 3.0 - vp.x)
        assert abs(wrap_angle(to_box - vp.yaw)) < math.radians(config.visibility.hfov_deg / 2)


def test_faces_have_outward_normals(config):
    values, origin = court_map(box(3.0, 5.0, w=0.9, d=0.3, rot=30.0))
    grid = MapGrid(values, RES, origin, (CX, CY))
    boxes = find_obstacles(grid, config.landmarks.min_obstacle_area_m2)
    assert len(boxes) == 1
    faces = cut_faces(grid, boxes, config.candidates.face_length_m)
    centre = np.array(boxes[0].centre_m)
    for f in faces:
        mid = np.array(f.middle)
        assert np.dot(mid - centre, f.normal) > 0.0
        assert math.isclose(math.hypot(*f.normal), 1.0)
        # The normal is square to the face.
        side = np.array(f.end) - np.array(f.start)
        assert abs(np.dot(side, f.normal)) < 1e-5     # ends rounded to 1 um
        assert 0.15 <= f.length_m <= 0.45
    assert sum(f.length_m for f in faces) == pytest.approx(
        2 * sum(boxes[0].size_m), abs=1e-6)


def test_rotated_boxes_covered(config):
    boxes = [box(2.0, 3.0, 0.8, 0.4, 20.0), box(4.0, 6.5, 0.5, 0.5, 45.0),
             box(1.5, 8.0, 0.3, 0.3)]
    values, origin = court_map(*boxes)
    result = plan_viewpoints(values, RES, origin, (CX, CY), config)
    assert len(result.obstacles) == 3
    assert result.blind == ()
    check_plan(result, values, config)


def test_walls_are_not_obstacles(config):
    result = plan(config)
    assert result.obstacles == [] and result.faces == [] and result.viewpoints == []


def test_face_against_wall_dropped(config):
    # A box flush with the x = 0 wall: its wall side has nothing to see.
    values, origin = court_map(box(0.3, 5.0))
    grid = MapGrid(values, RES, origin, (CX, CY))
    faces = cut_faces(grid, find_obstacles(grid, config.landmarks.min_obstacle_area_m2),
                      config.candidates.face_length_m)
    assert len(faces) == 6
    assert all(f.normal != (-1.0, 0.0) for f in faces)


def test_deterministic(config):
    boxes = [box(2.0, 3.0, 0.8, 0.4, 20.0), box(4.0, 6.5)]
    first = plan(config, *boxes)
    second = plan(config, *boxes)
    assert first == second


def test_occluded_face_needs_other_viewpoint(config):
    # Two boxes in a row: the faces between them are seen only from the side.
    boxes = [box(3.0, 4.0, 1.2, 0.4), box(3.0, 5.4, 1.2, 0.4)]
    values, origin = court_map(*boxes)
    result = plan_viewpoints(values, RES, origin, (CX, CY), config)
    check_plan(result, values, config)


def test_unknown_floor_has_no_candidates(config):
    values, origin = court_map(box(3.0, 5.0), unknown=np.array(
        [[0.0, 0.0], [CX, 0.0], [CX, 4.0], [0.0, 4.0]]))
    grid = MapGrid(values, RES, origin, (CX, CY))
    positions = candidate_positions(grid, config.candidates.spacing_m, 0.35)
    assert len(positions) > 0
    assert positions[:, 1].min() > 4.0 - 1e-9


def test_candidates_keep_clearance(config):
    values, origin = court_map(box(3.0, 5.0))
    grid = MapGrid(values, RES, origin, (CX, CY))
    positions = candidate_positions(grid, 0.25, 0.35)
    # On the lattice, inside the court with clearance, clear of the box.
    assert np.allclose(positions / 0.25, np.round(positions / 0.25))
    assert positions.min() >= 0.35 - 1e-9
    assert (positions[:, 0] <= CX - 0.35).all() and (positions[:, 1] <= CY - 0.35).all()
    gap = np.maximum(np.abs(positions - [3.0, 5.0]) - 0.3, 0.0)
    assert (np.hypot(gap[:, 0], gap[:, 1]) >= 0.35 - 1e-9).all()
    # Sorted by y then x.
    order = np.lexsort((positions[:, 0], positions[:, 1]))
    assert (order == np.arange(len(positions))).all()


def test_box_in_tight_gap_is_blind(config):
    # A box in a pocket closed on three sides by wall and blocks, narrower
    # than the car: its inner faces cannot be seen.
    wall = [box(1.0, 4.0, 1.6, 0.2), box(1.0, 5.0, 1.6, 0.2), box(1.75, 4.5, 0.1, 1.2)]
    values, origin = court_map(*wall, box(1.2, 4.5, 0.2, 0.2))
    tight = dataclasses.replace(
        config, candidates=dataclasses.replace(config.candidates, max_blind_fraction=0.0),
        visibility=dataclasses.replace(config.visibility, max_incidence_deg=30.0))
    with pytest.raises(CoverageError) as info:
        plan_viewpoints(values, RES, origin, (CX, CY), tight)
    assert 'cannot be seen' in str(info.value)
    loose = dataclasses.replace(
        tight, candidates=dataclasses.replace(tight.candidates, max_blind_fraction=1.0))
    result = plan_viewpoints(values, RES, origin, (CX, CY), loose)
    assert len(result.blind) > 0
    check_plan(result, values, config)


def test_no_candidates_is_coverage_error(config):
    robot = dataclasses.replace(config.robot, radius_m=1.0, clearance_margin_m=0.5)
    huge = dataclasses.replace(config, robot=robot)
    values, origin = court_map(box(3.0, 5.0))
    grid = MapGrid(values, RES, origin, (CX, CY))
    cramped = dataclasses.replace(huge.candidates, max_blind_fraction=0.2)
    with pytest.raises(CoverageError):
        small = values.copy()
        # Court only 2 m wide around the box: no room for a 3 m wide car.
        small[(grid.px < 2.0) | (grid.px > 4.0)] = OCCUPANCY_OCCUPIED
        plan_viewpoints(small, RES, origin, (CX, CY),
                        dataclasses.replace(huge, candidates=cramped))


def test_camera_offset_moves_the_view(config):
    shifted = dataclasses.replace(config, robot=dataclasses.replace(config.robot, camera_x_m=0.2))
    values, origin = court_map(box(3.0, 5.0))
    result = plan_viewpoints(values, RES, origin, (CX, CY), shifted)
    assert result.blind == ()
    assert len(result.viewpoints) >= 1


# ----------------------------------------------------------------- walls

def test_wall_faces_cut_and_face_into_the_court(config):
    values, origin = court_map()
    grid = MapGrid(values, RES, origin, (CX, CY))
    faces = cut_wall_faces(grid, 0.30)
    assert all(f.on_wall and f.obstacle == WALL for f in faces)
    assert len(faces) == 2 * (round(CX / 0.30) + round(CY / 0.30))
    assert sum(f.length_m for f in faces) == pytest.approx(2 * (CX + CY))
    for f in faces:
        mx, my = f.middle
        nx, ny = f.normal
        # On a wall, and a step along the normal is inside the court.
        assert min(mx, CX - mx, my, CY - my) == pytest.approx(0.0, abs=1e-9)
        x, y = mx + 0.1 * nx, my + 0.1 * ny
        assert 0.0 < x < CX and 0.0 < y < CY
    assert cut_wall_faces(grid, 0.0) == []


def test_wall_face_behind_a_flush_box_dropped(config):
    values, origin = court_map(box(3.0, 0.3, w=0.6, d=0.6))   # flush with the y = 0 wall
    grid = MapGrid(values, RES, origin, (CX, CY))
    faces = cut_wall_faces(grid, 0.30)
    assert len(faces) == 2 * (round(CX / 0.30) + round(CY / 0.30)) - 2
    assert not any(f.middle[1] == 0.0 and 2.7 < f.middle[0] < 3.3 for f in faces)


def test_walls_covered_with_the_boxes(config):
    walled = with_walls(config)
    values, origin = court_map(box(3.0, 5.0))
    result = plan_viewpoints(values, RES, origin, (CX, CY), walled)
    walls = [i for i, f in enumerate(result.faces) if f.on_wall]
    assert len(walls) == 2 * (round(CX / 0.30) + round(CY / 0.30))
    assert [f.obstacle for f in result.faces[:8]] == [0] * 8   # box faces first
    assert result.blind == ()
    check_plan(result, values, walled)
    boxes_only = plan_viewpoints(values, RES, origin, (CX, CY), config)
    assert len(result.viewpoints) > len(boxes_only.viewpoints)
    assert 'wall faces' in result.summary()


def test_empty_court_still_covers_the_walls(config):
    values, origin = court_map()
    result = plan_viewpoints(values, RES, origin, (CX, CY), with_walls(config))
    assert result.obstacles == [] and result.blind == ()
    assert len(result.viewpoints) > 0
    assert plan_viewpoints(values, RES, origin, (CX, CY), config).viewpoints == []


# ----------------------------------------------------------------- cover

def test_greedy_cover_picks_largest_then_lowest():
    seen = np.array([
        [1, 1, 0, 0],
        [0, 1, 1, 1],
        [1, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=bool)
    assert greedy_cover(seen) == [1, 0]
    assert greedy_cover(np.zeros((3, 2), dtype=bool)) == []
    # Ties go to the lowest index.
    assert greedy_cover(np.array([[1, 0], [1, 0], [0, 1]], dtype=bool)) == [0, 2]


def test_bad_grid_rejected():
    with pytest.raises(ValueError):
        MapGrid(np.zeros((0, 3), dtype=np.int8), RES, (0.0, 0.0), (CX, CY))
    with pytest.raises(ValueError):
        MapGrid(np.zeros((3, 3), dtype=np.int8), 0.0, (0.0, 0.0), (CX, CY))


def test_bumps_on_a_wall_are_not_obstacles(config):
    # A ragged wall: a thin strip and a nub inside the court, against the wall.
    strip = box(CX - 0.04, 3.0, w=0.08, d=0.6)
    nub = box(2.0, 0.05, w=0.2, d=0.1)
    real = box(3.0, 5.0)
    flush = box(CX - 0.375, 7.0, w=0.75, d=0.75)        # a real box against the wall
    values, origin = court_map(strip, nub, real, flush)
    grid = MapGrid(values, RES, origin, (CX, CY))
    band = config.landmarks.wall_exclusion_band_m
    found = find_obstacles(grid, config.landmarks.min_obstacle_area_m2, band)
    centres = sorted(round(b.centre_m[1], 1) for b in found)
    assert centres == [5.0, 7.0]
    result = plan(config, strip, nub, real, flush)
    assert len(result.obstacles) == 2 and result.blind == ()


def test_greedy_cover_takes_kept_rows_first():
    seen = np.array([
        [1, 1, 0, 0],
        [0, 1, 1, 1],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
    ], dtype=bool)
    assert greedy_cover(seen, first=[0]) == [0, 1]
    # A kept row that adds nothing is dropped.
    assert greedy_cover(seen, first=[1, 3, 2]) == [1, 2]


def test_replan_keeps_poses_that_still_work(config):
    first = plan(config, box(2.0, 3.0), box(4.5, 7.0))
    poses = [(vp.x, vp.y, vp.yaw) for vp in first.viewpoints]
    values, origin = court_map(box(2.0, 3.0), box(4.5, 7.4))     # second box moved 0.4 m
    again = plan_for_arena(values, RES, origin, ARENA, config, keep=poses)
    check_plan(again, values, config)
    kept = [(vp.x, vp.y, vp.yaw) for vp in again.viewpoints]
    # Every pose for the box that did not move is kept, bit for bit.
    unmoved = [p for p, vp in zip(poses, first.viewpoints)
               if all(first.faces[f].obstacle == _index_near(first, 2.0, 3.0) for f in vp.faces)]
    assert unmoved and all(p in kept for p in unmoved)


def _index_near(result, x, y):
    return min(range(len(result.obstacles)),
               key=lambda k: math.hypot(result.obstacles[k].centre_m[0] - x,
                                        result.obstacles[k].centre_m[1] - y))


def test_obstacles_changed():
    a = [box(2.0, 3.0), box(4.0, 6.0)]
    assert not obstacles_changed(a, [box(2.05, 3.0), box(4.0, 6.1, w=0.65)], 0.15)
    assert obstacles_changed(a, [box(2.3, 3.0), box(4.0, 6.0)], 0.15)
    assert obstacles_changed(a, [box(2.0, 3.0), box(4.0, 6.0, w=0.9)], 0.15)
    assert obstacles_changed(a, a[:1], 0.15)
    assert not obstacles_changed([], [], 0.15)


# ------------------------------------------------------------ fixed list

PACKAGE_CONFIG = Path(__file__).resolve().parent.parent / 'config'


def test_installed_fixed_list_loads_inside_the_court():
    arena = load_arena_config(PACKAGE_CONFIG / 'arena.yaml')
    poses = load_static_viewpoints(PACKAGE_CONFIG / 'viewpoints.yaml', court_size(arena))
    assert len(poses) == 44
    assert poses[0] == (2.25, 2.25, pytest.approx(-3 * math.pi / 4, abs=1e-6))
    assert len(set(poses)) == len(poses)


def test_fixed_list_wraps_yaw(tmp_path):
    path = tmp_path / 'v.yaml'
    path.write_text('viewpoints:\n  - {x: 1.0, y: 2.0, yaw: 7.0}\n')
    ((x, y, yaw),) = load_static_viewpoints(path)
    assert (x, y) == (1.0, 2.0) and yaw == pytest.approx(7.0 - 2 * math.pi)


@pytest.mark.parametrize('text', [
    'other: []\n',
    'viewpoints: {x: 1}\n',
    'viewpoints:\n  - {x: 1.0, y: 2.0}\n',
    'viewpoints:\n  - {x: 1.0, y: 2.0, yaw: 0.0, z: 1}\n',
    'viewpoints:\n  - {x: .nan, y: 2.0, yaw: 0.0}\n',
    'viewpoints:\n  - {x: one, y: 2.0, yaw: 0.0}\n',
    'viewpoints:\n  - {x: 9.0, y: 2.0, yaw: 0.0}\n',
])
def test_bad_fixed_list_rejected(tmp_path, text):
    path = tmp_path / 'v.yaml'
    path.write_text(text)
    with pytest.raises(DataFileError):
        load_static_viewpoints(path, (6.38, 9.72))


def test_missing_fixed_list_rejected(tmp_path):
    with pytest.raises(DataFileError):
        load_static_viewpoints(tmp_path / 'none.yaml')
