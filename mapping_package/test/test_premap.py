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

"""Tests for mapping_package.premap."""

import dataclasses
import math
from pathlib import Path
import time

from mapping_package.config import load_mapping_config
from mapping_package.geometry import matrix_from_transform, quaternion_from_yaw
from mapping_package.grid import LogOddsGrid
from mapping_package.io_utils import load_raw_grid
from mapping_package.premap import (
    FrameStats, OCCUPANCY_FREE, OCCUPANCY_OCCUPIED, OCCUPANCY_UNKNOWN, occupancy_values,
    PremapRecorder, RecorderTotals)
import numpy as np
import pytest

MAPPING_YAML = Path(__file__).resolve().parent.parent / 'config' / 'mapping.yaml'
_LOADED = load_mapping_config(MAPPING_YAML)
# Heading correction is off in the shipped mapping.yaml (it hurt on the real
# court); these tests turn it on with the values it was tuned with.
SHIPPED = dataclasses.replace(_LOADED, heading=dataclasses.replace(
    _LOADED.heading, search_yaw_deg=2.0, relock_frames=30))
# stride 1 so the tests control exactly which points are used; the grid
# range equal to the cloud range unless a test says otherwise.
CFG = dataclasses.replace(SHIPPED, cloud=dataclasses.replace(
    SHIPPED.cloud, stride=1, grid_max_range_m=SHIPPED.cloud.max_range_m))
CAM_H = CFG.robot.camera_height_m
P_OCC = CFG.grid.p_occupied
IDENTITY_Q = (0.0, 0.0, 0.0, 1.0)


def pitch_q(angle):
    """Quaternion (x, y, z, w) for a rotation about y (positive tips x towards -z)."""
    return (0.0, math.sin(angle / 2.0), 0.0, math.cos(angle / 2.0))


def to_camera(levelled_points, translation, quaternion):
    """Inverse of the recorder's levelling: points in odom axes at the camera -> camera frame."""
    rot = matrix_from_transform(translation, quaternion)[:3, :3]
    return np.asarray(levelled_points, dtype=np.float64) @ rot


def prob_at(recorder, x, y):
    """Occupancy probability of the cell holding odom point (x, y)."""
    ix, iy, inside = recorder.grid.world_to_cell(np.array([[x, y]]))
    assert inside[0]
    return float(recorder.grid.probability()[iy[0], ix[0]])


def wall_at(x, height=0.30):
    """A short vertical strip of points across y at distance x, ``height`` above the floor."""
    return [(x, y, height - CAM_H) for y in np.linspace(-0.2, 0.2, 9)]


# ------------------------------------------------------------- placement

def test_wall_ahead_is_occupied_and_space_before_it_is_free():
    rec = PremapRecorder(CFG)
    for _ in range(2):          # one hit gives p_hit (0.70), two pass p_occupied (0.75)
        rec.add_frame(np.array(wall_at(2.0)), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert prob_at(rec, 2.0, 0.0) >= P_OCC
    assert prob_at(rec, 1.0, 0.0) < 0.5
    assert prob_at(rec, -1.0, 0.0) == pytest.approx(0.5)     # behind the camera: unseen


def test_floor_points_are_not_obstacles():
    rec = PremapRecorder(CFG)
    floor = [(2.0, y, -CAM_H) for y in np.linspace(-0.2, 0.2, 9)]
    stats = rec.add_frame(np.array(floor), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert stats.n_obstacle == 0
    assert not rec.grid.observed_mask().any()


def test_pose_translation_and_yaw_move_the_hits():
    rec = PremapRecorder(CFG)
    q = quaternion_from_yaw(math.pi / 2.0)          # camera looks along odom +y
    for _ in range(2):
        rec.add_frame(np.array(wall_at(2.0)), (1.0, 2.0, 0.0), q)
    assert prob_at(rec, 1.0, 4.0) >= P_OCC
    assert prob_at(rec, 1.0, 3.0) < 0.5
    assert prob_at(rec, 3.0, 2.0) == pytest.approx(0.5)


def test_camera_odom_height_is_not_used():
    # Vertical odom drift must not change which points are obstacles.
    rec = PremapRecorder(CFG)
    stats = rec.add_frame(np.array(wall_at(2.0)), (0.0, 0.0, 5.0), IDENTITY_Q)
    assert stats.n_obstacle == 9


@pytest.mark.parametrize('pitch_deg', [-20.0, -5.0, 5.0, 20.0])
def test_tilted_camera_is_levelled(pitch_deg):
    q = pitch_q(math.radians(pitch_deg))
    t = (0.0, 0.0, 0.0)
    wall = to_camera(wall_at(2.0), t, q)
    floor = to_camera([(1.5, 0.0, -CAM_H), (2.5, 0.3, -CAM_H)], t, q)
    rec = PremapRecorder(CFG)
    for _ in range(2):
        stats = rec.add_frame(np.vstack([wall, floor]), t, q)
    assert stats.n_obstacle == 9               # wall kept, floor dropped
    assert prob_at(rec, 2.0, 0.0) >= P_OCC
    assert prob_at(rec, 2.5, 0.3) == pytest.approx(0.5)


def test_tilt_matters():
    # The same camera-frame points read as level would misplace the floor:
    # with the camera pitched down 20 degrees, floor ahead appears high.
    q = pitch_q(math.radians(20.0))
    floor = to_camera([(1.5, 0.0, -CAM_H)], (0.0, 0.0, 0.0), q)
    assert floor[0, 2] + CAM_H > CFG.cloud.obstacle_z_min_m
    rec = PremapRecorder(CFG)
    assert rec.add_frame(floor, (0.0, 0.0, 0.0), q).n_obstacle == 0


def test_points_beyond_max_range_are_dropped():
    rec = PremapRecorder(CFG)
    far = wall_at(CFG.cloud.max_range_m + 0.5)
    stats = rec.add_frame(np.array(far), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert stats.n_used == 0
    assert not rec.grid.observed_mask().any()


# ------------------------------------------------------------ stats

def test_frame_stats_and_totals():
    rec = PremapRecorder(CFG)
    pts = np.array(wall_at(2.0) + [(2.0, 0.0, -CAM_H), (math.nan, 0.0, 0.0)])
    stats = rec.add_frame(pts, (0.0, 0.0, 0.0), IDENTITY_Q)
    ix, iy, _ = rec.grid.world_to_cell(np.array(wall_at(2.0))[:, :2])
    cells = len(set(zip(ix.tolist(), iy.tolist())))
    assert stats == FrameStats(n_input=11, n_used=10, n_obstacle=9, n_hit_cells=cells)
    rec.add_frame(pts, (0.0, 0.0, 0.0), IDENTITY_Q)
    totals = rec.totals()
    assert isinstance(totals, RecorderTotals)
    assert (totals.frames, totals.n_input, totals.n_obstacle) == (2, 22, 18)
    assert totals.n_occupied >= 1


def room(yaw_deg, height=0.30):
    """Camera-frame wall points of a 4 x 3 m room round the camera, turned by ``yaw_deg``."""
    side = np.arange(-1.0, 1.0001, 0.05)
    xy = np.vstack([np.stack([np.full_like(side, 2.0), 1.5 * side], axis=1),
                    np.stack([np.full_like(side, -2.0), 1.5 * side], axis=1),
                    np.stack([2.0 * side, np.full_like(side, 1.5)], axis=1),
                    np.stack([2.0 * side, np.full_like(side, -1.5)], axis=1)])
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    xy = xy @ np.array([[c, s], [-s, c]])
    return np.column_stack([xy, np.full(len(xy), height - CAM_H)])


def test_court_axis_is_reported_once_set():
    rec = PremapRecorder(CFG)
    assert rec.axis_deg is None
    assert rec.totals().axis_deg is None
    for _ in range(CFG.heading.lock_frames):
        stats = rec.add_frame(room(7.0), (0.0, 0.0, 0.0), IDENTITY_Q)
        assert rec.axis_deg is None
    stats = rec.add_frame(room(7.0), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert stats.heading_event == 'locked'
    assert not stats.turned
    assert stats.contrast >= CFG.heading.min_contrast
    assert rec.axis_deg == pytest.approx(7.0, abs=0.2)
    assert rec.totals().axis_deg == rec.axis_deg


def test_heading_error_after_the_axis_is_set_is_turned():
    rec = PremapRecorder(CFG)
    for _ in range(CFG.heading.lock_frames + 1):
        rec.add_frame(room(0.0), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert rec.axis_deg is not None
    # odom drifts: it says the camera turned 1 degree, but the camera did not
    # move, so the walls appear turned by 1 degree.
    stats = rec.add_frame(room(0.0), (0.0, 0.0, 0.0), quaternion_from_yaw(math.radians(1.0)))
    assert stats.turned
    assert stats.turn_deg == pytest.approx(-CFG.heading.gain * 1.0, abs=0.15)
    totals = rec.totals()
    assert totals.n_turned == 1
    assert math.degrees(totals.correction[2]) == pytest.approx(stats.turn_deg)


def test_points_past_grid_max_range_are_not_marked():
    cfg = dataclasses.replace(CFG, cloud=dataclasses.replace(CFG.cloud, grid_max_range_m=3.0))
    rec = PremapRecorder(cfg)
    stats = rec.add_frame(np.array(wall_at(2.0) + wall_at(5.0)), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert stats.n_obstacle == 18
    assert prob_at(rec, 2.0, 0.0) > 0.5
    ix, iy, _ = rec.grid.world_to_cell(np.array([[4.0, 0.0], [5.0, 0.0]]))
    assert not rec.grid.observed_mask()[iy, ix].any()


def test_empty_frame_is_counted():
    rec = PremapRecorder(CFG)
    stats = rec.add_frame(np.empty((0,)), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert stats == FrameStats(0, 0, 0, 0)
    assert rec.totals().frames == 1


def test_input_is_not_changed():
    pts = np.array(wall_at(2.0))
    before = pts.copy()
    PremapRecorder(CFG).add_frame(pts, (0.5, 0.5, 0.0), pitch_q(0.2))
    np.testing.assert_array_equal(pts, before)


def test_stride_from_config_is_applied():
    rec = PremapRecorder(SHIPPED)               # shipped stride is 4
    stats = rec.add_frame(np.array(wall_at(2.0) * 4), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert stats.n_used == 9


def test_grid_is_centred_as_asked():
    rec = PremapRecorder(CFG, center_xy=(1.0, -2.0))
    assert rec.grid.center_xy == pytest.approx((1.0, -2.0))


# ------------------------------------------------------- one ray per cell

def scene(n=4000, seed=1):
    """Camera-level points: floor nearby and wall points 2-7 m away, mixed."""
    rng = np.random.RandomState(seed)
    ang = rng.uniform(-0.9, 0.9, n)
    dist = rng.uniform(2.0, 7.0, n)
    z = rng.uniform(-CAM_H, 0.8, n)
    return np.stack([dist * np.cos(ang), dist * np.sin(ang), z], axis=1)


def per_point_grid(pts, t, q):
    """Reference: the same frame integrated with one ray per obstacle point."""
    from mapping_package.cloud import process_cloud
    from mapping_package.grid import LogOddsGrid
    m = matrix_from_transform(t, q)
    res = process_cloud(pts @ m[:3, :3].T, CFG.cloud, CAM_H)
    grid = LogOddsGrid.from_config(CFG.grid)
    grid.integrate_scan((m[0, 3], m[1, 3]), res.obstacle_xy + m[:2, 3],
                        max_range_m=CFG.cloud.max_range_m)
    return grid


def test_hit_cells_match_one_ray_per_point():
    t, q = (0.3, -0.2, 0.0), quaternion_from_yaw(0.4)
    pts = scene()
    rec = PremapRecorder(CFG)
    rec.add_frame(pts, t, q)
    ref = per_point_grid(pts, t, q)
    np.testing.assert_array_equal(rec.grid.log_odds > 0, ref.log_odds > 0)


def test_free_cells_nearly_match_one_ray_per_point():
    t, q = (0.0, 0.0, 0.0), IDENTITY_Q
    pts = scene()
    rec = PremapRecorder(CFG)
    rec.add_frame(pts, t, q)
    free, ref_free = rec.grid.log_odds < 0, per_point_grid(pts, t, q).log_odds < 0
    # Measured on this scene: 465 of about 13,200 free cells differ (3.5 %),
    # in both directions, mostly within 2 cells of a hit.
    assert int((free & ~ref_free).sum()) <= 0.05 * int(ref_free.sum())
    assert int((ref_free & ~free).sum()) <= 0.05 * int(ref_free.sum())


def test_n_hit_cells_counts_distinct_cells():
    rec = PremapRecorder(CFG)
    same_cell = [(2.01, 0.01, 0.2), (2.02, 0.02, 0.3), (2.03, 0.03, 0.4)]
    assert rec.add_frame(np.array(same_cell), (0.0, 0.0, 0.0), IDENTITY_Q).n_hit_cells == 1


def test_hit_at_max_range_is_still_marked():
    # A point just inside max_range (at camera height, so 3D range = 2D range)
    # at 45 degrees, whose cell centre lies just beyond max_range.
    r = (CFG.cloud.max_range_m - 0.001) / math.sqrt(2.0)
    rec = PremapRecorder(CFG)
    centre = rec.grid.cell_to_world(*[a for a in rec.grid.world_to_cell(np.array([[r, r]]))[:2]])
    assert math.hypot(*centre[0]) > CFG.cloud.max_range_m
    stats = rec.add_frame(np.array([(r, r, 0.0)]), (0.0, 0.0, 0.0), IDENTITY_Q)
    assert stats.n_hit_cells == 1
    assert prob_at(rec, r, r) > 0.5


def test_obstacle_outside_grid_still_carves_inside_it():
    # Camera near the grid edge looking out: the hit is off the grid, the ray is not.
    edge = CFG.grid.half_size_m
    rec = PremapRecorder(CFG)
    stats = rec.add_frame(np.array([(1.0, 0.0, 0.3 - CAM_H)]), (edge - 0.5, 0.0, 0.0),
                          IDENTITY_Q)
    assert stats.n_hit_cells == 0
    assert prob_at(rec, edge - 0.2, 0.0) < 0.5


# --------------------------------------------------------- occupancy preview

def logit(p):
    """Log-odds of probability p."""
    return math.log(p / (1.0 - p))


def small_grid():
    """A 4 x 4 grid (1 m cells) with its lower left corner at (-2, -2)."""
    return LogOddsGrid(resolution_m=1.0, half_size_m=2.0, p_hit=0.7, p_miss=0.4,
                       p_min=0.12, p_max=0.97)


def test_occupancy_values_classify_cells():
    grid = small_grid()
    log_odds = np.zeros((4, 4), dtype=np.float32)
    log_odds[0, 0] = logit(0.9)       # occupied
    log_odds[0, 1] = logit(0.2)       # free
    log_odds[0, 2] = logit(0.6)       # between: unknown
    grid.load_log_odds(log_odds)
    values = occupancy_values(grid, 0.35, 0.75)
    assert values.dtype == np.int8
    assert values.shape == (16,)
    assert values[:4].tolist() == [OCCUPANCY_OCCUPIED, OCCUPANCY_FREE, OCCUPANCY_UNKNOWN,
                                   OCCUPANCY_UNKNOWN]
    assert (values[4:] == OCCUPANCY_UNKNOWN).all()


def test_occupancy_thresholds_are_inclusive():
    grid = small_grid()
    log_odds = np.zeros((4, 4), dtype=np.float32)
    log_odds[0, 0] = logit(0.75)
    log_odds[0, 1] = logit(0.35)
    grid.load_log_odds(log_odds)
    values = occupancy_values(grid, 0.35, 0.75)
    assert values[:2].tolist() == [OCCUPANCY_OCCUPIED, OCCUPANCY_FREE]


def test_occupancy_layout_matches_occupancy_grid_message():
    # OccupancyGrid: data[row * width + col], row 0 at the origin's y, col 0 at its x.
    grid = small_grid()
    ix, iy, _ = grid.world_to_cell(np.array([[1.5, -0.5]]))     # col 3, row 1
    log_odds = np.zeros((4, 4), dtype=np.float32)
    log_odds[iy[0], ix[0]] = logit(0.9)
    grid.load_log_odds(log_odds)
    values = occupancy_values(grid, 0.35, 0.75)
    ox, oy = grid.origin_xy
    res, width = grid.resolution_m, grid.size
    idx = int(np.flatnonzero(values == OCCUPANCY_OCCUPIED)[0])
    row, col = divmod(idx, width)
    assert (ox + (col + 0.5) * res, oy + (row + 0.5) * res) == (1.5, -0.5)


def test_occupancy_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        occupancy_values(small_grid(), 0.6, 0.75)


def test_recorder_occupancy_uses_config_thresholds():
    rec = PremapRecorder(CFG)
    for _ in range(2):
        rec.add_frame(np.array(wall_at(2.0)), (0.0, 0.0, 0.0), IDENTITY_Q)
    values = rec.occupancy()
    np.testing.assert_array_equal(
        values, occupancy_values(rec.grid, CFG.grid.p_free, CFG.grid.p_occupied))
    assert (values == OCCUPANCY_OCCUPIED).sum() == rec.totals().n_occupied
    assert (values == OCCUPANCY_FREE).sum() > 0


# ------------------------------------------------------------ errors

@pytest.mark.parametrize('pts', [np.zeros((4, 2)), np.zeros((3,)), np.zeros((2, 3, 1))])
def test_bad_point_shape_leaves_grid_unchanged(pts):
    rec = PremapRecorder(CFG)
    with pytest.raises(ValueError, match='shape'):
        rec.add_frame(pts, (0.0, 0.0, 0.0), IDENTITY_Q)
    assert rec.totals().frames == 0


@pytest.mark.parametrize('t, q', [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
    ((math.nan, 0.0, 0.0), IDENTITY_Q),
    ((0.0, 0.0), IDENTITY_Q),
])
def test_bad_transform_leaves_grid_unchanged(t, q):
    rec = PremapRecorder(CFG)
    with pytest.raises(ValueError):
        rec.add_frame(np.array(wall_at(2.0)), t, q)
    assert rec.totals().frames == 0
    assert not rec.grid.observed_mask().any()


# ---------------------------------------------------------------- saving

def test_save_round_trip(tmp_path):
    rec = PremapRecorder(CFG)
    for _ in range(3):
        rec.add_frame(np.array(wall_at(2.0)), (0.2, -0.1, 0.0), quaternion_from_yaw(0.3))
    path = tmp_path / 'premap' / 'raw_grid.npz'
    rec.save(path, frame_id='odom')
    raw = load_raw_grid(path)
    assert raw.frame_id == 'odom'
    np.testing.assert_array_equal(raw.to_grid().log_odds, rec.grid.log_odds)


def test_save_rejects_empty_frame_id(tmp_path):
    with pytest.raises(ValueError, match='frame_id'):
        PremapRecorder(CFG).save(tmp_path / 'raw_grid.npz', frame_id=' ')


# ------------------------------------------------------------ timing

def test_full_zed_frame_time_is_reported():
    """
    Rough timing only; never fails on speed.  Run with ``-s`` to see it.

    A ZED-sized frame (320 x 180) of a court-like view: 40 % floor within
    3 m, the rest on a wall about 6 m away across a 110 degree view.  The
    figure is for this machine, not the Jetson.
    """
    rng = np.random.RandomState(0)
    n = 320 * 180
    ang = rng.uniform(-0.96, 0.96, n)
    near = rng.uniform(0.0, 1.0, n) < 0.4
    dist = np.where(near, rng.uniform(0.3, 3.0, n), 6.0 / np.maximum(np.cos(ang), 0.6))
    z = np.where(near, -CAM_H, rng.uniform(0.0, 1.0, n))
    pts = np.stack([dist * np.cos(ang), dist * np.sin(ang), z], axis=1)
    # Grid range as the cloud range, so the 6 m wall is marked too.
    rec = PremapRecorder(dataclasses.replace(SHIPPED, cloud=dataclasses.replace(
        SHIPPED.cloud, grid_max_range_m=SHIPPED.cloud.max_range_m)))
    start = time.perf_counter()
    stats = rec.add_frame(pts, (0.0, 0.0, 0.0), IDENTITY_Q)
    elapsed = time.perf_counter() - start
    print(f'\nadd_frame, {n} points, stride {SHIPPED.cloud.stride}: {elapsed * 1000:.1f} ms '
          f'({stats.n_obstacle} obstacle points, {stats.n_hit_cells} hit cells)')
    assert stats.n_hit_cells > 0
