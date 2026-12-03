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

"""Tests for mapping_package.grid."""

import math
from pathlib import Path

import numpy as np
import pytest
from mapping_package.geometry import Rigid2D
from mapping_package.grid import LogOddsGrid

from mapping_package.config import load_mapping_config

MAPPING_YAML = Path(__file__).resolve().parent.parent / 'config' / 'mapping.yaml'

KW = {'p_hit': 0.7, 'p_miss': 0.4, 'p_min': 0.12, 'p_max': 0.97}


def make(res=0.1, half=2.0, **over):
    args = dict(resolution_m=res, half_size_m=half, **KW)
    args.update(over)
    return LogOddsGrid(**args)


def cell_of(g, x, y):
    ix, iy, inside = g.world_to_cell(np.array([[x, y]]))
    assert inside[0]
    return int(iy[0]), int(ix[0])


def test_size_and_origin():
    g = make(res=0.1, half=2.0)
    assert g.size == 40
    assert g.origin_xy == pytest.approx((-2.0, -2.0))
    assert g.log_odds.shape == (40, 40)
    assert not g.observed_mask().any()


def test_size_rounds_up_and_centres():
    g = make(res=0.3, half=1.0)
    assert g.size == 7
    assert g.origin_xy == pytest.approx((-1.05, -1.05))


def test_custom_center():
    g = make(center_xy=(5.0, -3.0))
    assert g.origin_xy == pytest.approx((3.0, -5.0))


@pytest.mark.parametrize('over', [
    dict(res=0.0), dict(res=-0.1), dict(res=math.nan), dict(half=0.0),
    dict(half=0.05), dict(p_hit=0.5), dict(p_hit=1.0), dict(p_miss=0.5),
    dict(p_miss=0.0), dict(p_min=0.5), dict(p_max=0.5),
    dict(p_hit=math.nan), dict(center_xy=(math.inf, 0.0)),
])
def test_constructor_rejects_bad_values(over):
    with pytest.raises(ValueError):
        make(**over)


def test_world_cell_round_trip():
    g = make()
    pts = np.array([[0.04, 0.04], [-1.93, 1.57], [1.0, -1.0]])
    ix, iy, inside = g.world_to_cell(pts)
    assert inside.all()
    centres = g.cell_to_world(ix, iy)
    assert np.all(np.abs(centres - pts) <= g.resolution_m / 2 + 1e-9)


def test_cell_boundary_belongs_to_upper_cell():
    g = make()
    ix, _, _ = g.world_to_cell(np.array([[0.0, 0.0]]))
    assert ix[0] == 20


def test_outside_and_nonfinite_flagged():
    g = make()
    pts = np.array([[5.0, 0.0], [0.0, -5.0], [math.nan, 0.0], [0.0, math.inf],
                    [0.0, 0.0]])
    _, _, inside = g.world_to_cell(pts)
    assert inside.tolist() == [False, False, False, False, True]


def test_upper_edge_is_outside():
    g = make()
    _, _, inside = g.world_to_cell(np.array([[2.0, 0.0]]))
    assert not inside[0]


def test_empty_points():
    g = make()
    assert g.integrate_scan((0, 0), np.empty((0, 2)), max_range_m=5) == 0
    assert g.integrate_scan((0, 0), np.array([]), max_range_m=5) == 0
    assert not g.observed_mask().any()


def test_bad_point_shape_rejected():
    g = make()
    with pytest.raises(ValueError):
        g.integrate_scan((0, 0), np.zeros((3, 3)), max_range_m=5)
    with pytest.raises(ValueError):
        g.world_to_cell(np.zeros(4))


def test_hit_cell_becomes_occupied_and_ray_free():
    g = make()
    used = g.integrate_scan((0.05, 0.05), np.array([[1.05, 0.05]]), max_range_m=5)
    assert used == 1
    assert g.log_odds[cell_of(g, 1.05, 0.05)] > 0
    assert g.log_odds[cell_of(g, 0.55, 0.05)] < 0
    assert g.log_odds[cell_of(g, 0.05, 0.05)] < 0
    assert g.log_odds[cell_of(g, 1.55, 0.05)] == 0


def test_many_points_in_one_cell_count_once():
    g = make()
    pts = np.tile([[1.05, 0.05]], (500, 1))
    g.integrate_scan((0.05, 0.05), pts, max_range_m=5)
    expected = math.log(0.7 / 0.3)
    assert g.log_odds[cell_of(g, 1.05, 0.05)] == pytest.approx(expected, rel=1e-5)


def test_free_cell_increment_once_per_scan():
    g = make()
    pts = np.array([[1.05, 0.05], [1.05, 0.06], [1.04, 0.05]])
    g.integrate_scan((0.05, 0.05), pts, max_range_m=5)
    expected = math.log(0.4 / 0.6)
    assert g.log_odds[cell_of(g, 0.55, 0.05)] == pytest.approx(expected, rel=1e-5)


def test_hit_wins_over_free_in_same_scan():
    g = make()
    pts = np.array([[1.05, 0.05], [2.0 - 0.05, 0.05]])
    g.integrate_scan((0.05, 0.05), pts, max_range_m=5)
    assert g.log_odds[cell_of(g, 1.05, 0.05)] > 0


def test_repeated_scans_accumulate_and_clamp():
    g = make()
    for _ in range(100):
        g.integrate_scan((0.05, 0.05), np.array([[1.05, 0.05]]), max_range_m=5)
    assert g.log_odds[cell_of(g, 1.05, 0.05)] == pytest.approx(
        math.log(0.97 / 0.03), rel=1e-5)
    assert g.log_odds[cell_of(g, 0.55, 0.05)] == pytest.approx(
        math.log(0.12 / 0.88), rel=1e-5)


def test_a_cell_can_recover_after_noise():
    g = make()
    g.integrate_scan((0.05, 0.05), np.array([[1.05, 0.05]]), max_range_m=5)
    for _ in range(30):
        g.integrate_scan((0.05, 0.05), np.array([[1.85, 0.05]]), max_range_m=5)
    assert g.log_odds[cell_of(g, 1.05, 0.05)] < 0


def test_range_filter_and_nonfinite_dropped():
    g = make()
    pts = np.array([[1.05, 0.05], [1.95, 0.05], [math.nan, 0.0]])
    used = g.integrate_scan((0.05, 0.05), pts, max_range_m=1.5)
    assert used == 1
    assert g.log_odds[cell_of(g, 1.95, 0.05)] == 0


def test_points_outside_grid_do_not_crash():
    g = make()
    pts = np.array([[10.0, 0.0], [1.05, 0.05]])
    assert g.integrate_scan((0.05, 0.05), pts, max_range_m=20) == 2
    assert g.log_odds[cell_of(g, 1.05, 0.05)] > 0
    assert g.log_odds[cell_of(g, 1.85, 0.05)] < 0


def test_sensor_outside_grid_still_works():
    g = make()
    g.integrate_scan((-3.0, 0.05), np.array([[0.05, 0.05]]), max_range_m=10)
    assert g.log_odds[cell_of(g, 0.05, 0.05)] > 0
    assert g.log_odds[cell_of(g, -1.5, 0.05)] < 0


def test_diagonal_ray():
    g = make()
    g.integrate_scan((-1.0, -1.0), np.array([[1.0, 1.0]]), max_range_m=10)
    assert g.log_odds[cell_of(g, 0.0, 0.0)] < 0
    assert g.log_odds[cell_of(g, 1.0, 1.0)] > 0


def test_ray_leaves_no_gaps():
    g = make(res=0.05, half=3.0)
    g.integrate_scan((-2.5, -2.0), np.array([[2.5, 1.7]]), max_range_m=20)
    free = np.argwhere(g.log_odds < 0)
    assert len(free) > 0
    # Consecutive cells along the ray differ by at most one in each axis.
    order = np.argsort(free[:, 1])
    steps = np.abs(np.diff(free[order], axis=0))
    assert steps[:, 1].max() <= 1


def test_chunking_matches_single_pass(monkeypatch):
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.9, 1.9, size=(300, 2))
    a = make()
    a.integrate_scan((0.0, 0.0), pts, max_range_m=10)
    import mapping_package.grid as grid_mod
    monkeypatch.setattr(grid_mod, '_CHUNK_ROWS', 7)
    b = make()
    b.integrate_scan((0.0, 0.0), pts, max_range_m=10)
    assert np.array_equal(a.log_odds, b.log_odds)


def test_hits_only_does_not_carve():
    g = make()
    n = g.integrate_hits_only(np.array([[1.05, 0.05], [1.06, 0.05], [9.0, 9.0]]))
    assert n == 1
    assert g.log_odds[cell_of(g, 1.05, 0.05)] > 0
    assert (g.log_odds < 0).sum() == 0


def test_masks_and_probability():
    g = make()
    for _ in range(5):
        g.integrate_scan((0.05, 0.05), np.array([[1.05, 0.05]]), max_range_m=5)
    hit, free, empty = (cell_of(g, 1.05, 0.05), cell_of(g, 0.55, 0.05),
                        cell_of(g, 1.55, 0.05))
    assert g.occupied_mask(0.75)[hit]
    assert g.free_mask(0.35)[free]
    assert not g.occupied_mask(0.75)[free]
    assert not g.free_mask(0.35)[hit]
    assert g.unknown_mask(0.35, 0.75)[empty]
    assert not g.unknown_mask(0.35, 0.75)[hit]
    assert not g.unknown_mask(0.35, 0.75)[free]
    p = g.probability()
    assert p.dtype == np.float32
    assert p[empty] == pytest.approx(0.5)
    assert p[hit] > 0.9
    assert g.observed_mask()[hit]
    assert not g.observed_mask()[empty]


def test_mask_thresholds_are_inclusive():
    g = make()
    g.integrate_hits_only(np.array([[1.05, 0.05]]))
    exact = float(g.probability()[cell_of(g, 1.05, 0.05)])
    assert g.occupied_mask(exact - 1e-4)[cell_of(g, 1.05, 0.05)]
    assert not g.occupied_mask(exact + 1e-4)[cell_of(g, 1.05, 0.05)]


@pytest.mark.parametrize('t', [0.5, 1.0, 0.2, math.nan])
def test_occupied_threshold_validation(t):
    with pytest.raises(ValueError):
        make().occupied_mask(t)


@pytest.mark.parametrize('t', [0.5, 0.0, 0.8, math.nan])
def test_free_threshold_validation(t):
    with pytest.raises(ValueError):
        make().free_mask(t)


def test_from_config_matches_shipped_yaml():
    cfg = load_mapping_config(MAPPING_YAML).grid
    g = LogOddsGrid.from_config(cfg, center_xy=(1.0, 2.0))
    assert g.resolution_m == cfg.resolution_m
    assert g.size == math.ceil(2 * cfg.half_size_m / cfg.resolution_m)
    extent = g.size * g.resolution_m
    assert g.origin_xy == pytest.approx((1.0 - extent / 2, 2.0 - extent / 2))
    g.integrate_scan((1.0, 2.0), np.array([[3.0, 2.0]]), max_range_m=10)
    assert g.probability().max() == pytest.approx(cfg.p_hit, abs=1e-4)
    assert g.probability().min() == pytest.approx(cfg.p_miss, abs=1e-4)


def test_integrate_cloud_applies_transform():
    g = make()
    # Sensor at (1, 0) facing +y: a point 1 m ahead in the sensor frame is (1, 1).
    t_grid_sensor = Rigid2D.from_yaw(math.pi / 2, 1.0, 0.0)
    used = g.integrate_cloud(t_grid_sensor, np.array([[1.0, 0.0]]), max_range_m=5)
    assert used == 1
    assert g.log_odds[cell_of(g, 1.0, 1.0)] > 0
    assert g.log_odds[cell_of(g, 1.0, 0.5)] < 0
    assert g.log_odds[cell_of(g, 1.0, 0.0)] < 0


def test_integrate_cloud_empty():
    g = make()
    assert g.integrate_cloud(Rigid2D.identity(), np.empty((0, 2)), max_range_m=5) == 0


def test_log_odds_view_is_read_only():
    g = make()
    with pytest.raises(ValueError):
        g.log_odds[0, 0] = 1.0


@pytest.mark.parametrize('rng', [0.0, -1.0, math.nan])
def test_bad_max_range(rng):
    g = make()
    with pytest.raises(ValueError):
        g.integrate_scan((0, 0), np.array([[1.0, 0.0]]), max_range_m=rng)


def test_bad_sensor():
    g = make()
    with pytest.raises(ValueError):
        g.integrate_scan((math.nan, 0), np.array([[1.0, 0.0]]), max_range_m=5)


def test_properties_report_construction_values():
    g = make(res=0.1, half=2.0, center_xy=(1.0, -2.0))
    assert g.half_size_m == 2.0
    assert g.model == (0.7, 0.4, 0.12, 0.97)
    assert g.center_xy == pytest.approx((1.0, -2.0))


def test_load_log_odds_round_trip():
    a = make()
    a.integrate_scan((0.05, 0.05), np.array([[1.05, 0.05]]), max_range_m=5)
    b = make()
    b.load_log_odds(a.log_odds)
    assert np.array_equal(a.log_odds, b.log_odds)
    a.integrate_hits_only(np.array([[0.5, 0.5]]))
    assert not np.array_equal(a.log_odds, b.log_odds)  # b holds its own copy


def test_load_log_odds_rejects_bad_input():
    g = make()
    with pytest.raises(ValueError):
        g.load_log_odds(np.zeros((3, 3)))
    bad = np.zeros((g.size, g.size))
    bad[0, 0] = math.nan
    with pytest.raises(ValueError):
        g.load_log_odds(bad)
