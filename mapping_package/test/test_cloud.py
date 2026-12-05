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

"""Tests for mapping_package.cloud."""

import dataclasses
import math
from pathlib import Path
import time

from mapping_package.cloud import CloudResult, CloudStats, process_cloud
from mapping_package.config import load_mapping_config
import numpy as np
import pytest

MAPPING_YAML = Path(__file__).resolve().parent.parent / 'config' / 'mapping.yaml'
CFG = load_mapping_config(MAPPING_YAML)
# stride 1 so the tests control exactly which points are kept.
CLOUD = dataclasses.replace(CFG.cloud, stride=1)
CAM_H = CFG.robot.camera_height_m          # 0.10 in the shipped file
Z_MIN = CLOUD.obstacle_z_min_m             # 0.05 in the shipped file


def xyz_of(points):
    """Build a float64 (N, 3) array from a list of (x, y, z)."""
    return np.array(points, dtype=np.float64).reshape(-1, 3)


def at_height(x, y, height):
    """Camera-frame point at (x, y) that is ``height`` metres above the floor."""
    return (x, y, height - CAM_H)


# ------------------------------------------------------------------ heights

def test_obstacle_point_is_kept_and_floor_point_is_not():
    xyz = xyz_of([at_height(1.0, 0.5, 0.30), at_height(1.0, -0.5, 0.0)])
    res = process_cloud(xyz, CLOUD, CAM_H)
    assert isinstance(res, CloudResult)
    assert res.obstacle_xy.tolist() == [[1.0, 0.5]]


@pytest.mark.parametrize('height, kept', [
    (Z_MIN - 0.01, False), (Z_MIN, True), (Z_MIN + 0.01, True)])
def test_obstacle_height_limit_is_inclusive(height, kept):
    res = process_cloud(xyz_of([at_height(1.0, 0.0, height)]), CLOUD, CAM_H)
    assert (res.obstacle_xy.shape[0] == 1) is kept


@pytest.mark.parametrize('height', [0.61, 1.5, 3.0])
def test_tall_points_are_obstacles_because_there_is_no_upper_limit(height):
    # The map is 2D: anything above the floor blocks the car, however tall.
    res = process_cloud(xyz_of([at_height(2.0, 0.0, height)]), CLOUD, CAM_H)
    assert res.obstacle_xy.tolist() == [[2.0, 0.0]]


def test_points_below_the_floor_are_not_obstacles():
    res = process_cloud(xyz_of([(1.0, 0.0, -0.5)]), CLOUD, CAM_H)
    assert res.obstacle_xy.shape == (0, 2)
    assert res.stats.n_used == 1


def test_camera_height_shifts_all_heights():
    xyz = xyz_of([(1.0, 0.0, -0.05)])      # 0.05 m up if the camera is at 0.10
    assert process_cloud(xyz, CLOUD, 0.10).obstacle_xy.shape[0] == 1
    assert process_cloud(xyz, CLOUD, 0.05).obstacle_xy.shape[0] == 0


# ------------------------------------------------------------------- ranges

def test_min_and_max_range_use_straight_line_distance():
    z = 0.30 - CAM_H
    points = [(0.31, 0.0, z), (0.1, 0.0, z), (8.5, 0.0, z), (3.0, 0.0, z)]
    res = process_cloud(xyz_of(points), CLOUD, CAM_H)
    assert res.obstacle_xy[:, 0].tolist() == [0.31, 3.0]
    assert res.stats.n_used == 2


def test_range_uses_all_three_axes():
    # x alone is inside max_range_m, but the full distance is not.
    x = CLOUD.max_range_m - 0.1
    res = process_cloud(xyz_of([(x, 0.0, 2.0)]), CLOUD, CAM_H)
    assert res.stats.n_used == 0


def test_range_limits_are_inclusive():
    res = process_cloud(
        xyz_of([(CLOUD.min_range_m, 0.0, 0.0), (CLOUD.max_range_m, 0.0, 0.0)]), CLOUD, CAM_H)
    assert res.stats.n_used == 2


# --------------------------------------------------------- bad or thin data

def test_non_finite_points_are_dropped():
    z = 0.30 - CAM_H
    xyz = xyz_of([(1.0, 0.0, z), (math.nan, 0.0, z), (1.0, math.inf, z), (1.0, 0.0, -math.inf)])
    res = process_cloud(xyz, CLOUD, CAM_H)
    assert res.obstacle_xy.tolist() == [[1.0, 0.0]]
    assert res.stats.n_input == 4
    assert res.stats.n_used == 1


def test_all_nan_cloud_gives_no_points():
    # The ZED fills invalid depth with NaN; a covered lens gives a cloud of only NaN.
    res = process_cloud(np.full((100, 3), np.nan), CLOUD, CAM_H)
    assert res.obstacle_xy.shape == (0, 2)
    assert (res.stats.n_input, res.stats.n_used, res.stats.n_obstacle) == (100, 0, 0)


def test_stride_keeps_every_nth_point_and_counts_the_input():
    z = 0.30 - CAM_H
    xyz = xyz_of([(1.0 + i * 0.01, 0.0, z) for i in range(10)])
    res = process_cloud(xyz, dataclasses.replace(CLOUD, stride=4), CAM_H)
    assert res.obstacle_xy[:, 0] == pytest.approx([1.0, 1.04, 1.08])
    assert res.stats.n_input == 10
    assert res.stats.n_used == 3


def test_stats_are_consistent():
    z_ob, z_fl = 0.30 - CAM_H, -CAM_H
    xyz = xyz_of([
        (1.0, 0.0, z_ob), (1.0, 0.1, z_ob), (1.0, 0.2, z_fl), (1.0, 0.3, z_fl),
        (20.0, 0.0, z_ob), (math.nan, 0.0, 0.0)])
    s = process_cloud(xyz, CLOUD, CAM_H).stats
    assert s == CloudStats(n_input=6, n_used=4, n_obstacle=2)


@pytest.mark.parametrize('empty', [np.empty((0, 3)), np.empty((0,)), []])
def test_empty_cloud(empty):
    res = process_cloud(empty, CLOUD, CAM_H)
    assert res.obstacle_xy.shape == (0, 2)
    assert res.stats == CloudStats(n_input=0, n_used=0, n_obstacle=0)


# ----------------------------------------------------------- inputs, outputs

def test_input_is_not_modified():
    xyz = xyz_of([at_height(1.0, 0.0, 0.0), at_height(1.0, 0.0, 0.3), (math.nan, 0, 0)])
    before = xyz.copy()
    process_cloud(xyz, dataclasses.replace(CLOUD, stride=2), CAM_H)
    np.testing.assert_array_equal(xyz, before)   # NaN equals NaN here; works on numpy 1.17


def test_output_does_not_share_memory_with_the_input():
    xyz = xyz_of([at_height(1.0, 0.0, 0.3)])
    res = process_cloud(xyz, CLOUD, CAM_H)
    res.obstacle_xy[0, 0] = 99.0
    assert xyz[0, 0] == 1.0


def test_float32_input_gives_float64_two_column_output():
    # The ZED publishes float32 x, y, z.
    xyz = xyz_of([at_height(1.0, 0.0, 0.3)]).astype(np.float32)
    res = process_cloud(xyz, CLOUD, CAM_H)
    assert res.obstacle_xy.dtype == np.float64 and res.obstacle_xy.shape == (1, 2)


@pytest.mark.parametrize('xyz', [
    np.zeros((3, 2)), np.zeros((3, 4)), np.zeros(3), np.zeros((2, 3, 3))])
def test_bad_shapes_are_rejected(xyz):
    with pytest.raises(ValueError, match=r'shape \(N, 3\)'):
        process_cloud(xyz, CLOUD, CAM_H)


@pytest.mark.parametrize('height', [0.0, -0.1, math.nan, math.inf])
def test_bad_camera_height_is_rejected(height):
    with pytest.raises(ValueError, match='camera_height_m'):
        process_cloud(xyz_of([(1.0, 0.0, 0.0)]), CLOUD, height)


def test_results_are_frozen():
    res = process_cloud(xyz_of([at_height(1.0, 0.0, 0.3)]), CLOUD, CAM_H)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.stats = None


def test_large_cloud_runs_quickly_enough_for_a_node_callback():
    # 1e6 points is about 17 frames of the ZED's 320x180 cloud, so this
    # leaves a wide margin at about 10 Hz.  The 2 s limit is loose on
    # purpose so a slow CI machine does not fail it.
    rng = np.random.default_rng(3)
    xyz = rng.uniform(-6, 6, size=(1_000_000, 3))
    start = time.perf_counter()
    process_cloud(xyz, CFG.cloud, CAM_H)           # shipped stride
    assert time.perf_counter() - start < 2.0
