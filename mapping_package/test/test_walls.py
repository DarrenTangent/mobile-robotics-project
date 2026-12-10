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

"""Tests for mapping_package.walls, on synthetic courts."""

import dataclasses
import math
from pathlib import Path
import time

from mapping_package.config import load_arena_config, load_mapping_config
from mapping_package.errors import WallFitError
from mapping_package.geometry import Rigid2D
from mapping_package.grid import LogOddsGrid
from mapping_package.walls import fit_court, fit_court_in_grid, occupied_points
import numpy as np
import pytest

CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config'
# The shipped arena has a glass wall (red to yellow), which is never fitted.
# Most tests check the fit itself, so they use the arena without it.
ARENA_GLASS = load_arena_config(CONFIG_DIR / 'arena.yaml')
ARENA = dataclasses.replace(ARENA_GLASS, glass_wall=())
CFG = load_mapping_config(CONFIG_DIR / 'mapping.yaml')
WALLS = CFG.walls
L = ARENA.court_length_m
W = ARENA.court_width_m
# Distance of the start from its corner, along each wall (inside the zone).
START_INSET = (0.45, 0.35)
STEP = 0.05


def _extents(length=L, width=W, first_wall=ARENA.first_wall):
    """Return the court size along map x and map y."""
    return (length, width) if first_wall == 'long' else (width, length)


# Court size along map x and y for the shipped arena.yaml.
X, Y = _extents()


def _map_corners(length=L, width=W, first_wall=ARENA.first_wall):
    x, y = _extents(length, width, first_wall)
    return [(0.0, 0.0), (x, 0.0), (x, y), (0.0, y)]


def _corner_map(colour, length=L, width=W, first_wall=ARENA.first_wall):
    """Return the court corner of a zone in the map frame."""
    k = ARENA.corner_zones_ccw.index(colour)
    return np.array(_map_corners(length, width, first_wall)[k])


def _start_map(colour, length=L, width=W, first_wall=ARENA.first_wall):
    """Return a start position inside the zone of ``colour``, in the map frame."""
    corner = _corner_map(colour, length, width, first_wall)
    centre = np.array(_extents(length, width, first_wall)) / 2
    return corner + np.sign(centre - corner) * np.array(START_INSET)


def _wall_points(length=L, width=W, skip=(), gaps=(), step=STEP,
                 first_wall=ARENA.first_wall):
    """
    Return points along the court walls in the map frame.

    ``skip`` holds wall indices to leave out (wall k runs from corner k to
    k + 1).  ``gaps`` holds (wall, from_m, to_m) stretches to leave out.
    """
    corners = _map_corners(length, width, first_wall)
    out = []
    for k in range(4):
        if k in skip:
            continue
        a = np.array(corners[k])
        b = np.array(corners[(k + 1) % 4])
        span = float(np.hypot(*(b - a)))
        s = np.arange(0.0, span, step)
        for wall, lo, hi in gaps:
            if wall == k:
                s = s[(s < lo) | (s > hi)]
        out.append(a + np.outer(s / span, b - a))
    return np.concatenate(out)


def _box(cx, cy, size, step=STEP):
    """Return the outline of a square obstacle in the map frame."""
    half = size / 2
    s = np.arange(-half, half, step)
    edges = [np.stack([s, np.full_like(s, -half)], 1), np.stack([s, np.full_like(s, half)], 1),
             np.stack([np.full_like(s, -half), s], 1), np.stack([np.full_like(s, half), s], 1)]
    return np.concatenate(edges) + (cx, cy)


def _to_odom(points_map, start_colour, yaw, length=L, width=W, first_wall=ARENA.first_wall):
    """
    Move map points into an odom frame at the start, heading ``yaw`` in the map.

    Returns (points_odom, t_odom_map).
    """
    start = _start_map(start_colour, length, width, first_wall)
    t_map_odom = Rigid2D.from_yaw(yaw, *start)
    t_odom_map = t_map_odom.inverse()
    return t_odom_map.apply(points_map), t_odom_map


def _arena(**changes):
    return dataclasses.replace(ARENA, **changes)


def _assert_frame(fit, expected, tol_m=0.02, tol_deg=0.5):
    diff_deg = (math.degrees(fit.t_odom_map.yaw - expected.yaw) + 180.0) % 360.0 - 180.0
    assert abs(diff_deg) <= tol_deg
    assert fit.t_odom_map.tx == pytest.approx(expected.tx, abs=tol_m)
    assert fit.t_odom_map.ty == pytest.approx(expected.ty, abs=tol_m)


def _assert_corners(fit, length=L, width=W, tol_m=0.02, first_wall=ARENA.first_wall):
    for colour, xy in fit.corners_map().items():
        np.testing.assert_allclose(
            xy, _corner_map(colour, length, width, first_wall), atol=tol_m)


# ----------------------------------------------------------------- clean fits

@pytest.mark.parametrize('yaw_deg', [0.0, 17.0, 45.0, -100.0, 180.0, 233.0])
def test_clean_court_any_heading(yaw_deg):
    points, expected = _to_odom(_wall_points(), 'red', math.radians(yaw_deg))
    fit = fit_court(points, ARENA, WALLS)
    _assert_frame(fit, expected)
    _assert_corners(fit)
    assert fit.length_m == pytest.approx(L, abs=0.02)
    assert fit.width_m == pytest.approx(W, abs=0.02)
    assert fit.warnings == ()
    assert fit.n_inferred == 0


@pytest.mark.parametrize('first_wall', ['short', 'long'])
@pytest.mark.parametrize('start', ['red', 'yellow', 'blue', 'green'])
def test_each_start_zone_and_first_wall(start, first_wall):
    points, expected = _to_odom(
        _wall_points(first_wall=first_wall), start, math.radians(30.0), first_wall=first_wall)
    fit = fit_court(points, _arena(premap_start_zone=start, first_wall=first_wall), WALLS)
    _assert_frame(fit, expected)
    _assert_corners(fit, first_wall=first_wall)
    assert fit.length_m == pytest.approx(L, abs=0.02)
    assert fit.width_m == pytest.approx(W, abs=0.02)


def test_walls_follow_the_corner_order():
    points, _ = _to_odom(_wall_points(), 'red', 0.4)
    fit = fit_court(points, ARENA, WALLS)
    zones = ARENA.corner_zones_ccw
    for k, wall in enumerate(fit.walls):
        a = np.array(fit.corners_odom[zones[k]])
        b = np.array(fit.corners_odom[zones[(k + 1) % 4]])
        along = (b - a) / np.hypot(*(b - a))
        np.testing.assert_allclose(wall.direction, along, atol=1e-9)
        # The wall point lies on the edge between the two corners.
        rel = np.array(wall.point) - a
        assert abs(rel[0] * along[1] - rel[1] * along[0]) < 0.02
        assert wall.n_inliers >= WALLS.min_inliers
        assert not wall.inferred


def test_shipped_map_frame_red_origin_x_towards_yellow():
    # Shipped arena.yaml: red to yellow is the short entrance wall.
    assert ARENA.corner_zones_ccw[0] == 'red'
    assert ARENA.first_wall == 'short'
    points, _ = _to_odom(_wall_points(), 'red', 1.0)
    fit = fit_court(points, ARENA, WALLS)
    corners = fit.corners_map()
    np.testing.assert_allclose(corners['red'], (0.0, 0.0), atol=0.02)
    np.testing.assert_allclose(corners['yellow'], (W, 0.0), atol=0.02)
    np.testing.assert_allclose(corners['blue'], (W, L), atol=0.02)
    np.testing.assert_allclose(corners['green'], (0.0, L), atol=0.02)


def test_same_input_same_fit():
    points, _ = _to_odom(_wall_points(), 'red', 0.3)
    a = fit_court(points, ARENA, WALLS)
    b = fit_court(points, ARENA, WALLS)
    assert a.t_odom_map == b.t_odom_map


# --------------------------------------------------------- realistic clutter

def _cluttered_court():
    rng = np.random.default_rng(7)
    parts = [_wall_points(gaps=[(1, 2.0, 3.5)])]
    # Map x spans X, map y spans Y; the boxes are placed as fractions of them.
    for fx, fy, size in [(0.3, 0.3, 0.5), (0.65, 0.55, 0.6), (0.25, 0.75, 0.3),
                         (0.75, 0.2, 0.4)]:
        parts.append(_box(fx * X, fy * Y, size))
    # A room wall 1.2 m behind the wall at x = X, and clutter outside y = 0.
    s = np.arange(-1.0, Y + 1.0, STEP)
    parts.append(np.stack([np.full_like(s, X + 1.2), s], 1))
    parts.append(rng.uniform((-2.0, -2.0), (X + 2.0, -0.5), size=(150, 2)))
    points = np.concatenate(parts)
    return points + rng.normal(0.0, 0.015, size=points.shape)


@pytest.mark.parametrize('yaw_deg', [0.0, 63.0, -150.0])
def test_noise_obstacles_gap_and_clutter(yaw_deg):
    points, expected = _to_odom(_cluttered_court(), 'red', math.radians(yaw_deg))
    fit = fit_court(points, ARENA, WALLS)
    _assert_frame(fit, expected, tol_m=0.03)
    _assert_corners(fit, tol_m=0.03)
    assert fit.n_inferred == 0


def test_through_the_grid():
    points, expected = _to_odom(_cluttered_court(), 'red', math.radians(-35.0))
    grid = LogOddsGrid.from_config(CFG.grid)
    for _ in range(3):
        grid.integrate_hits_only(points)
    cells = occupied_points(grid, CFG.grid.p_occupied)
    assert len(cells) > 500
    fit = fit_court_in_grid(grid, ARENA, CFG)
    _assert_frame(fit, expected, tol_m=0.04, tol_deg=0.7)
    _assert_corners(fit, tol_m=0.04)


def test_timing_print():
    points, _ = _to_odom(_cluttered_court(), 'red', 0.5)
    begin = time.perf_counter()
    fit_court(points, ARENA, WALLS)
    elapsed = time.perf_counter() - begin
    print(f'fit_court on {len(points)} points: {elapsed * 1000:.0f} ms')


# ------------------------------------------------------------- missing walls

@pytest.mark.parametrize('missing', [0, 1, 2, 3])
def test_one_missing_wall_is_inferred(missing):
    points, expected = _to_odom(_wall_points(skip=(missing,)), 'red', 0.6)
    fit = fit_court(points, ARENA, WALLS)
    _assert_frame(fit, expected)
    _assert_corners(fit)
    assert fit.n_inferred == 1
    assert fit.walls[missing].inferred
    assert fit.walls[missing].n_inliers == 0
    assert any('not found' in w for w in fit.warnings)


@pytest.mark.parametrize('skip', [(0, 1), (0, 2), (1, 3)])
def test_two_missing_walls_raise(skip):
    points, _ = _to_odom(_wall_points(skip=skip), 'red', 0.6)
    with pytest.raises(WallFitError, match='not found'):
        fit_court(points, ARENA, WALLS)


def test_too_few_points_raise():
    with pytest.raises(WallFitError, match='too few'):
        fit_court(np.zeros((3, 2)), ARENA, WALLS)


def test_no_line_raises():
    rng = np.random.default_rng(1)
    points = rng.uniform(-5.0, 5.0, size=(400, 2))
    with pytest.raises(WallFitError):
        fit_court(points, ARENA, WALLS)


# -------------------------------------------------- wrong arena declarations

def test_wrong_parity_start_zone_raises():
    # Started at red, declared yellow: the next wall counter-clockwise from the
    # start is short, but with first_wall short, yellow (index 1) needs a long one.
    points, _ = _to_odom(_wall_points(), 'red', 0.2)
    with pytest.raises(WallFitError, match='does not match corner_zones_ccw'):
        fit_court(points, _arena(premap_start_zone='yellow'), WALLS)


def test_wrong_first_wall_raises():
    # The court has red to yellow short; arena.yaml claiming long is caught.
    points, _ = _to_odom(_wall_points(), 'red', 0.2)
    with pytest.raises(WallFitError, match='first_wall'):
        fit_court(points, _arena(first_wall='long'), WALLS)


def test_clockwise_layout_raises():
    # Mirror the court: the same zones now run clockwise.
    points = _wall_points() * (1.0, -1.0)
    start = _start_map('red') * (1.0, -1.0)
    with pytest.raises(WallFitError, match='does not match corner_zones_ccw'):
        fit_court(points, ARENA, WALLS, start_xy=start)


def test_diagonal_start_zone_is_not_detected():
    # Documented limit: the diagonal zone has the same parity, so the map is
    # turned by 180 degrees without an error.
    points, t_odom_map = _to_odom(_wall_points(), 'red', 0.2)
    fit = fit_court(points, _arena(premap_start_zone='blue'), WALLS)
    true_red = t_odom_map.apply(_corner_map('red'))
    np.testing.assert_allclose(fit.corners_odom['blue'], true_red, atol=0.02)


def test_start_away_from_corners_raises():
    points = _wall_points()
    with pytest.raises(WallFitError, match='not in a corner zone'):
        fit_court(points, ARENA, WALLS, start_xy=(X / 2, Y / 2))


# ------------------------------------------------------------------ size checks

def test_small_size_difference_warns():
    length = L + 0.06
    points, expected = _to_odom(_wall_points(length=length), 'red', 0.3, length=length)
    fit = fit_court(points, ARENA, WALLS)
    assert fit.length_m == pytest.approx(length, abs=0.02)
    assert any('length' in w for w in fit.warnings)
    _assert_frame(fit, expected)


def test_length_and_width_scaled_differently_raises():
    # Only the width is 0.2 m short: no single scale fits both.
    width = W - 0.2
    points, _ = _to_odom(_wall_points(width=width), 'red', 0.3, width=width)
    with pytest.raises(WallFitError, match='after scaling'):
        fit_court(points, ARENA, WALLS)


# ------------------------------------------------------------------ odom scale

@pytest.mark.parametrize('missing', [None, 0, 1])
@pytest.mark.parametrize('scale', [0.95, 1.05])
def test_odom_scale_is_measured_and_removed(scale, missing):
    # The whole court is scaled, as odom with a distance scale error sees it.
    length, width = L * scale, W * scale
    skip = () if missing is None else (missing,)
    points, expected = _to_odom(
        _wall_points(length=length, width=width, skip=skip), 'red', 0.4,
        length=length, width=width)
    fit = fit_court(points, ARENA, WALLS)
    assert fit.scale == pytest.approx(scale, abs=0.003)
    assert any('scale' in w for w in fit.warnings)
    _assert_frame(fit, expected)
    # The map frame is in true metres.
    _assert_corners(fit)
    if missing is not None:
        assert fit.walls[missing].inferred


def test_map_and_odom_round_trip():
    length, width = L * 1.04, W * 1.04
    points, _ = _to_odom(_wall_points(length=length, width=width), 'red', 1.1,
                         length=length, width=width)
    fit = fit_court(points, ARENA, WALLS)
    xy = np.array([[1.0, 2.0], [5.0, -0.5]])
    np.testing.assert_allclose(fit.odom_to_map(fit.map_to_odom(xy)), xy, atol=1e-9)
    odom = fit.map_to_odom(np.array(_map_corners()))
    np.testing.assert_allclose(
        odom, [fit.corners_odom[c] for c in ARENA.corner_zones_ccw], atol=0.03)


def test_scale_without_odom_error_gives_no_warning():
    points, _ = _to_odom(_wall_points(), 'red', 0.2)
    fit = fit_court(points, ARENA, WALLS)
    assert fit.scale == pytest.approx(1.0, abs=0.003)
    assert not any('scale' in w for w in fit.warnings)


def test_large_odom_scale_raises():
    length, width = L * 1.12, W * 1.12
    points, _ = _to_odom(_wall_points(length=length, width=width), 'red', 0.3,
                         length=length, width=width)
    with pytest.raises(WallFitError, match='odom scale'):
        fit_court(points, ARENA, WALLS)


def test_skewed_wall_raises():
    points = _wall_points(skip=(1,))
    # Wall 1 (x = X) tilted by 1.5 degrees about its lower end: still one band
    # of points, but off square by more than the 0.5 degree tolerance here.
    s = np.arange(0.0, Y, STEP)
    tilt = math.radians(1.5)
    skewed = np.stack([X - s * math.sin(tilt), s * math.cos(tilt)], 1)
    points = np.concatenate([points, skewed])
    walls = dataclasses.replace(WALLS, angle_tolerance_deg=0.5)
    with pytest.raises(WallFitError, match='parallel or square'):
        fit_court(points, ARENA, walls, start_xy=_start_map('red'))


def test_steeply_skewed_wall_is_not_a_wall():
    # Tilted by 8 degrees the points spread over 1.4 m and form no band, so
    # the wall counts as missing and is inferred.
    points = _wall_points(skip=(1,))
    s = np.arange(0.0, Y, STEP)
    tilt = math.radians(8.0)
    skewed = np.stack([X - s * math.sin(tilt), s * math.cos(tilt)], 1)
    points = np.concatenate([points, skewed])
    fit = fit_court(points, ARENA, WALLS, start_xy=_start_map('red'))
    assert fit.walls[1].inferred


def test_clutter_behind_the_glass_wall_is_not_taken_for_it():
    # Seen on the real court: the glass wall gives no points, but clutter
    # 2 m behind it forms a band.  That band would put the start mid-court,
    # so the glass wall is inferred instead.
    points = _wall_points(skip=(0,))
    s = np.arange(0.2, X - 0.2, STEP)
    clutter = np.stack([s, np.full_like(s, -2.0)], 1)
    fit = fit_court(np.concatenate([points, clutter]), ARENA_GLASS, WALLS,
                    start_xy=_start_map('red'))
    assert fit.walls[0].inferred
    for k, colour in enumerate(ARENA.corner_zones_ccw):
        np.testing.assert_allclose(fit.corners_odom[colour], _map_corners()[k], atol=0.05)


def test_glass_wall_with_no_points_is_inferred():
    # The glass wall gives no band at all: the opposite wall alone places it.
    assert ARENA_GLASS.glass_wall == ('red', 'yellow')
    fit = fit_court(_wall_points(skip=(0,)), ARENA_GLASS, WALLS, start_xy=_start_map('red'))
    assert fit.walls[0].inferred
    assert not any(w.inferred for w in fit.walls[1:])
    for k, colour in enumerate(ARENA_GLASS.corner_zones_ccw):
        np.testing.assert_allclose(fit.corners_odom[colour], _map_corners()[k], atol=0.05)


def test_glass_wall_is_never_fitted_even_when_seen():
    fit = fit_court(_wall_points(), ARENA_GLASS, WALLS, start_xy=_start_map('red'))
    assert fit.walls[0].inferred
    _assert_corners(fit)


def test_missing_wall_opposite_the_glass_raises():
    with pytest.raises(WallFitError, match='opposite the glass wall'):
        # The glass wall happens to give a band, but the far wall is missing.
        fit_court(_wall_points(skip=(2,)), ARENA_GLASS, WALLS, start_xy=_start_map('red'))
