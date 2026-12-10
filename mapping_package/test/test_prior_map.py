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

"""Tests for prior_map.py and scripts/premap_process.py on a synthetic premap grid."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

from mapping_package.config import load_arena_config, load_mapping_config
from mapping_package.geometry import Rigid2D
from mapping_package.grid import LogOddsGrid
from mapping_package.io_utils import load_yaml, save_raw_grid
from mapping_package.premap import OCCUPANCY_FREE, OCCUPANCY_OCCUPIED, OCCUPANCY_UNKNOWN
from mapping_package.prior_map import (
    build_prior_map, fit_report, MARGIN_M, PGM_FREE, PGM_OCCUPIED, save_prior_map)
from mapping_package.walls import fit_court_in_grid
import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parent.parent
ARENA = load_arena_config(PACKAGE / 'config' / 'arena.yaml')
CFG = load_mapping_config(PACKAGE / 'config' / 'mapping.yaml')
X, Y = ARENA.court_width_m, ARENA.court_length_m      # red -> yellow is the short wall
START = (0.45, 0.35)                                  # in the red zone, map frame
YAW = math.radians(30.0)                              # odom x axis, seen in the map
BOX = (3.0, 5.0)                                      # centre of a 0.5 m box, map frame
STEP = 0.03


def _line(a, b):
    n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / STEP)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.array(a) + t * (np.array(b) - np.array(a))


def _scene_map():
    """Wall and box points in the map frame; the red-yellow wall is glass (no points)."""
    walls = [_line((X, 0), (X, Y)), _line((X, Y), (0, Y)), _line((0, Y), (0, 0))]
    # Smear: a second, fainter line 0.1 m inside the right wall.
    smear = _line((X - 0.1, 1.0), (X - 0.1, 3.0))
    s = np.arange(-0.25, 0.25 + 1e-9, STEP)
    gx, gy = np.meshgrid(s, s)
    box = np.stack([gx.ravel() + BOX[0], gy.ravel() + BOX[1]], 1)
    return np.concatenate(walls + [box]), smear


@pytest.fixture(scope='module')
def premap():
    """Return a premap grid in odom (start at origin, turned by YAW) and its court fit."""
    t_map_odom = Rigid2D.from_yaw(YAW, *START)
    t_odom_map = t_map_odom.inverse()
    solid, smear = _scene_map()
    grid = LogOddsGrid.from_config(CFG.grid)
    # Free floor: rays from a few places in the court to every solid point.
    for sx, sy in [(1.5, 2.0), (4.5, 2.0), (1.5, 7.5), (4.5, 7.5), (3.0, 3.0)]:
        sensor = t_odom_map.apply((sx, sy))
        hits = t_odom_map.apply(solid)
        for _ in range(2):
            grid.integrate_scan((float(sensor[0]), float(sensor[1])), hits, max_range_m=20.0)
    for _ in range(3):
        grid.integrate_hits_only(t_odom_map.apply(solid))
    for _ in range(12):
        grid.integrate_hits_only(t_odom_map.apply(smear))
    fit = fit_court_in_grid(grid, ARENA, CFG, rng=np.random.default_rng(0))
    return grid, fit


def _value(prior, x, y):
    ix = int((x - prior.origin_xy[0]) / prior.resolution_m)
    iy = int((y - prior.origin_xy[1]) / prior.resolution_m)
    return int(prior.values[iy, ix])


def test_fit_finds_the_court_frame(premap):
    _, fit = premap
    corners = fit.corners_map()
    np.testing.assert_allclose(corners['red'], (0.0, 0.0), atol=0.05)
    np.testing.assert_allclose(corners['green'], (0.0, Y), atol=0.05)
    assert fit.walls[ARENA.glass_wall_index()].inferred


def test_prior_map_is_in_the_court_frame(premap):
    grid, fit = premap
    prior = build_prior_map(grid, fit, ARENA, CFG)
    assert prior.origin_xy == (-MARGIN_M, -MARGIN_M)
    ny, nx = prior.values.shape
    assert nx == math.ceil((X + 2 * MARGIN_M) / grid.resolution_m)
    assert ny == math.ceil((Y + 2 * MARGIN_M) / grid.resolution_m)
    assert set(np.unique(prior.values)) <= {OCCUPANCY_FREE, OCCUPANCY_OCCUPIED, OCCUPANCY_UNKNOWN}
    # The box, where it is in the map frame.
    assert _value(prior, *BOX) == OCCUPANCY_OCCUPIED
    # Seen floor is free.
    assert _value(prior, 3.0, 3.0) == OCCUPANCY_FREE
    # Outside the court and on the walls, including the glass one, occupied.
    for x, y in [(-0.2, 5.0), (X + 0.2, 5.0), (3.0, -0.05), (3.0, Y + 0.05)]:
        assert _value(prior, x, y) == OCCUPANCY_OCCUPIED


def test_smear_just_inside_a_wall_is_cleared(premap):
    grid, fit = premap
    band = CFG.landmarks.wall_exclusion_band_m
    assert band > 0.1
    smear_cell = grid.world_to_cell(fit.map_to_odom(np.array([[X - 0.1, 2.0]])))
    assert grid.occupied_mask(CFG.grid.p_occupied)[smear_cell[1][0], smear_cell[0][0]]
    prior = build_prior_map(grid, fit, ARENA, CFG)
    assert _value(prior, X - 0.1, 2.0) == OCCUPANCY_FREE


def test_counts_match_the_values(premap):
    grid, fit = premap
    prior = build_prior_map(grid, fit, ARENA, CFG)
    counts = prior.counts()
    assert sum(counts.values()) == prior.values.size
    assert counts['occupied'] == int((prior.values == OCCUPANCY_OCCUPIED).sum())


def test_saved_map_reads_back_for_map_server(premap, tmp_path):
    grid, fit = premap
    prior = build_prior_map(grid, fit, ARENA, CFG)
    yaml_path = save_prior_map(prior, tmp_path)
    meta = load_yaml(yaml_path)
    assert meta['image'] == 'prior_map.pgm'
    assert meta['mode'] == 'trinary'
    assert meta['resolution'] == pytest.approx(grid.resolution_m)
    assert meta['origin'] == [-MARGIN_M, -MARGIN_M, 0.0]
    data = (tmp_path / 'prior_map.pgm').read_bytes()
    header = f'P5\n{prior.values.shape[1]} {prior.values.shape[0]}\n255\n'.encode()
    assert data.startswith(header)
    pixels = np.frombuffer(data[len(header):], dtype=np.uint8).reshape(prior.values.shape)
    # Row 0 of the image is the top of the map.
    np.testing.assert_array_equal(pixels[::-1] == PGM_OCCUPIED,
                                  prior.values == OCCUPANCY_OCCUPIED)
    np.testing.assert_array_equal(pixels[::-1] == PGM_FREE, prior.values == OCCUPANCY_FREE)


def test_report_has_the_fit_and_counts(premap):
    grid, fit = premap
    prior = build_prior_map(grid, fit, ARENA, CFG)
    report = fit_report(fit, ARENA, prior)
    assert report['court']['expected_length_m'] == ARENA.court_length_m
    assert report['court']['length_m'] == pytest.approx(Y, abs=0.05)
    assert len(report['walls']) == 4
    assert report['walls'][ARENA.glass_wall_index()]['inferred'] is True
    assert set(report['corners_map_m']) == set(ARENA.corner_zones_ccw)
    assert report['map_cells'] == prior.counts()
    assert report['t_premap_map']['yaw_deg'] == pytest.approx(-30.0, abs=1.0)


def _premap_process():
    spec = importlib.util.spec_from_file_location(
        'premap_process', PACKAGE / 'scripts' / 'premap_process.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_premap_process_writes_the_map(premap, tmp_path, capsys):
    grid, _ = premap
    raw = tmp_path / 'raw_grid.npz'
    save_raw_grid(raw, grid, frame_id='premap')
    code = _premap_process().main([str(raw), '--config', str(PACKAGE / 'config')])
    assert code == 0
    for name in ('prior_map.pgm', 'prior_map.yaml', 'premap_report.yaml'):
        assert (tmp_path / name).is_file()
    out = capsys.readouterr().out
    assert 'court' in out and 'inferred' in out


def test_premap_process_reports_a_bad_file(tmp_path, capsys):
    bad = tmp_path / 'raw_grid.npz'
    bad.write_bytes(b'not a grid')
    code = _premap_process().main([str(bad), '--config', str(PACKAGE / 'config')])
    assert code == 1
    assert capsys.readouterr().err
