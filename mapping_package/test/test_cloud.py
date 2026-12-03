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

import numpy as np
import pytest
from mapping_package.cloud import (
    AMBIGUOUS,
    NO_COLOUR,
    CloudResult,
    classify_sheet_colours,
    process_cloud,
    rgb_to_hsv,
)

from mapping_package.config import COLOURS, HsvRanges, load_mapping_config

MAPPING_YAML = Path(__file__).resolve().parent.parent / 'config' / 'mapping.yaml'
CFG = load_mapping_config(MAPPING_YAML)
# stride 1 so the tests control exactly which points are kept.
CLOUD = dataclasses.replace(CFG.cloud, stride=1)
CAM_H = CFG.robot.camera_height_m          # 0.10 in the shipped file

RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)
GREY = (128, 128, 128)


def cloud_of(points):
    """Build (xyz, rgb) arrays from a list of ((x, y, z), (r, g, b))."""
    xyz = np.array([p[0] for p in points], dtype=np.float64).reshape(-1, 3)
    rgb = np.array([p[1] for p in points], dtype=np.uint8).reshape(-1, 3)
    return xyz, rgb


def floor_z():
    """Camera-frame z of a point lying on the floor."""
    return -CAM_H


# ---------------------------------------------------------------- HSV

@pytest.mark.parametrize('rgb, hsv', [
    ((255, 0, 0), (0, 255, 255)),
    ((255, 255, 0), (30, 255, 255)),
    ((0, 255, 0), (60, 255, 255)),
    ((0, 255, 255), (90, 255, 255)),
    ((0, 0, 255), (120, 255, 255)),
    ((255, 0, 255), (150, 255, 255)),
    ((255, 255, 255), (0, 0, 255)),
    ((0, 0, 0), (0, 0, 0)),
    ((128, 128, 128), (0, 0, 128)),
])
def test_rgb_to_hsv_known_colours(rgb, hsv):
    out = rgb_to_hsv(np.array([rgb], dtype=np.uint8))
    assert out.dtype == np.uint8
    assert tuple(out[0]) == hsv


def test_rgb_to_hsv_matches_opencv_within_one_unit():
    cv2 = pytest.importorskip('cv2')
    rng = np.random.default_rng(1)
    px = rng.integers(0, 256, size=(50_000, 3), dtype=np.uint8)
    px = np.vstack([px, np.array([RED, BLUE, GREEN, YELLOW, GREY], dtype=np.uint8)])
    ref = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    mine = rgb_to_hsv(px)
    diff = np.abs(ref.astype(int) - mine.astype(int))
    diff[:, 0] = np.minimum(diff[:, 0], 180 - diff[:, 0])   # hue wraps at 180
    assert diff.max() <= 1


def test_rgb_to_hsv_hue_stays_below_180():
    rng = np.random.default_rng(2)
    px = rng.integers(0, 256, size=(20_000, 3), dtype=np.uint8)
    assert rgb_to_hsv(px)[:, 0].max() <= 179


def test_rgb_to_hsv_empty_and_bad_input():
    assert rgb_to_hsv(np.empty((0, 3), dtype=np.uint8)).shape == (0, 3)
    with pytest.raises(ValueError):
        rgb_to_hsv(np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        rgb_to_hsv(np.zeros((4, 4), dtype=np.uint8))


# ---------------------------------------------------------------- colours

def test_classify_shipped_ranges_on_pure_colours():
    px = np.array([RED, BLUE, GREEN, YELLOW, GREY], dtype=np.uint8)
    labels = classify_sheet_colours(px, CLOUD.sheet_hsv)
    expected = [COLOURS.index('red'), COLOURS.index('blue'),
                COLOURS.index('green'), COLOURS.index('yellow'), NO_COLOUR]
    assert labels.tolist() == expected
    assert labels.dtype == np.int8


def test_red_matches_on_both_sides_of_the_hue_wrap():
    # Slightly orange-red (hue near 0) and slightly pink-red (hue near 179).
    px = np.array([(255, 20, 0), (255, 0, 20)], dtype=np.uint8)
    hues = rgb_to_hsv(px)[:, 0]
    assert hues[0] <= 8 and hues[1] >= 172
    labels = classify_sheet_colours(px, CLOUD.sheet_hsv)
    assert labels.tolist() == [COLOURS.index('red')] * 2


def test_box_edges_are_inclusive():
    pixel = np.array([(200, 100, 50)], dtype=np.uint8)
    h, s, v = (int(x) for x in rgb_to_hsv(pixel)[0])
    never = ((0, 0, 0, 0, 0, 0),)

    def label_with(box):
        ranges = HsvRanges(red=(box,), blue=never, green=never, yellow=never)
        return classify_sheet_colours(pixel, ranges)[0]

    # A box that is exactly the pixel's own HSV includes it on every edge.
    assert label_with((h, s, v, h, s, v)) == COLOURS.index('red')
    # Moving any single edge one unit past the pixel excludes it.
    assert label_with((h + 1, s, v, 179, 255, 255)) == NO_COLOUR
    assert label_with((0, s + 1, v, 179, 255, 255)) == NO_COLOUR
    assert label_with((0, 0, v + 1, 179, 255, 255)) == NO_COLOUR
    assert label_with((0, 0, 0, h - 1, 255, 255)) == NO_COLOUR
    assert label_with((0, 0, 0, 179, s - 1, 255)) == NO_COLOUR
    assert label_with((0, 0, 0, 179, 255, v - 1)) == NO_COLOUR


def test_overlapping_colour_boxes_are_ambiguous():
    everything = (0, 0, 0, 179, 255, 255)
    ranges = HsvRanges(red=(everything,), blue=(everything,),
                       green=((0, 0, 0, 0, 0, 0),), yellow=((0, 0, 0, 0, 0, 0),))
    labels = classify_sheet_colours(np.array([RED], dtype=np.uint8), ranges)
    assert labels[0] == AMBIGUOUS


def test_classify_empty():
    labels = classify_sheet_colours(np.empty((0, 3), dtype=np.uint8), CLOUD.sheet_hsv)
    assert labels.shape == (0,)


# ---------------------------------------------------------------- process_cloud

def test_obstacle_point_in_band_is_kept_and_floor_point_is_not():
    z_obstacle = 0.30 - CAM_H          # 0.30 m above the floor
    xyz, rgb = cloud_of([
        ((1.0, 0.5, z_obstacle), GREY),
        ((1.0, -0.5, floor_z()), GREY),
    ])
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert isinstance(res, CloudResult)
    assert res.obstacle_xy.tolist() == [[1.0, 0.5]]
    assert all(p.shape == (0, 2) for p in res.sheet_xy.values())


@pytest.mark.parametrize('height, kept', [
    (0.04, False), (0.05, True), (0.60, True), (0.61, False)])
def test_obstacle_band_edges_are_inclusive(height, kept):
    xyz, rgb = cloud_of([((1.0, 0.0, height - CAM_H), GREY)])
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert (res.obstacle_xy.shape[0] == 1) is kept


def test_coloured_floor_points_are_grouped_by_colour():
    z = floor_z()
    xyz, rgb = cloud_of([
        ((1.0, 0.0, z), RED), ((1.1, 0.0, z), RED),
        ((0.0, 1.0, z), BLUE), ((0.0, -1.0, z), GREEN),
        ((-1.0, 0.0, z), YELLOW), ((1.0, 1.0, z), GREY),
    ])
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert set(res.sheet_xy) == set(COLOURS)
    assert res.sheet_xy['red'].tolist() == [[1.0, 0.0], [1.1, 0.0]]
    assert res.sheet_xy['blue'].tolist() == [[0.0, 1.0]]
    assert res.sheet_xy['green'].tolist() == [[0.0, -1.0]]
    assert res.sheet_xy['yellow'].tolist() == [[-1.0, 0.0]]
    assert res.stats.sheet_counts == {'red': 2, 'blue': 1, 'green': 1, 'yellow': 1}
    assert res.stats.n_floor == 6


def test_coloured_point_above_sheet_height_is_not_a_sheet_point():
    xyz, rgb = cloud_of([((1.0, 0.0, 0.10 - CAM_H), RED)])   # 10 cm up
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert res.sheet_xy['red'].shape[0] == 0
    assert res.obstacle_xy.shape[0] == 1      # but it is in the obstacle band


def test_sheet_height_limit_is_inclusive():
    xyz, rgb = cloud_of([
        ((1.0, 0.0, 0.04 - CAM_H), RED),
        ((1.0, 0.1, 0.0401 - CAM_H), RED),
    ])
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert res.sheet_xy['red'].tolist() == [[1.0, 0.0]]


def test_points_below_the_floor_still_count_as_floor():
    xyz, rgb = cloud_of([((1.0, 0.0, -0.5), RED)])
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert res.sheet_xy['red'].shape[0] == 1


def test_sheet_points_beyond_sheet_range_are_dropped():
    z = floor_z()
    near = math.sqrt(2.4 ** 2 - CAM_H ** 2)
    far = math.sqrt(2.6 ** 2 - CAM_H ** 2)
    xyz, rgb = cloud_of([((near, 0.0, z), RED), ((far, 0.0, z), RED)])
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert res.sheet_xy['red'].shape[0] == 1
    assert res.sheet_xy['red'][0, 0] == pytest.approx(near)


def test_min_and_max_range_use_straight_line_distance():
    z = 0.30 - CAM_H
    just_inside_min = (0.31, 0.0, z)
    too_close = (0.1, 0.0, z)
    too_far = (8.5, 0.0, z)
    ok = (3.0, 0.0, z)
    xyz, rgb = cloud_of([(p, GREY) for p in (just_inside_min, too_close, too_far, ok)])
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert res.obstacle_xy[:, 0].tolist() == [0.31, 3.0]
    assert res.stats.n_used == 2


def test_non_finite_points_are_dropped():
    z = 0.30 - CAM_H
    xyz, rgb = cloud_of([
        ((1.0, 0.0, z), GREY), ((math.nan, 0.0, z), GREY),
        ((1.0, math.inf, z), GREY), ((1.0, 0.0, -math.inf), GREY)])
    res = process_cloud(xyz, rgb, CLOUD, CAM_H)
    assert res.obstacle_xy.tolist() == [[1.0, 0.0]]
    assert res.stats.n_input == 4
    assert res.stats.n_used == 1


def test_stride_keeps_every_nth_point_and_counts_the_input():
    z = 0.30 - CAM_H
    xyz, rgb = cloud_of([((1.0 + i * 0.01, 0.0, z), GREY) for i in range(10)])
    res = process_cloud(xyz, rgb, dataclasses.replace(CLOUD, stride=4), CAM_H)
    assert res.obstacle_xy[:, 0] == pytest.approx([1.0, 1.04, 1.08])
    assert res.stats.n_input == 10
    assert res.stats.n_used == 3


def test_camera_height_shifts_all_heights():
    xyz, rgb = cloud_of([((1.0, 0.0, -0.05), GREY)])   # 0.05 m up if camera is 0.10
    assert process_cloud(xyz, rgb, CLOUD, 0.10).obstacle_xy.shape[0] == 1
    assert process_cloud(xyz, rgb, CLOUD, 0.05).obstacle_xy.shape[0] == 0


def test_ambiguous_floor_points_are_counted_and_dropped():
    everything = (0, 0, 0, 179, 255, 255)
    ranges = HsvRanges(red=(everything,), blue=(everything,),
                       green=((0, 0, 0, 0, 0, 0),), yellow=((0, 0, 0, 0, 0, 0),))
    cfg = dataclasses.replace(CLOUD, sheet_hsv=ranges)
    xyz, rgb = cloud_of([((1.0, 0.0, floor_z()), RED)])
    res = process_cloud(xyz, rgb, cfg, CAM_H)
    assert res.stats.n_ambiguous == 1
    assert all(p.shape[0] == 0 for p in res.sheet_xy.values())


def test_stats_are_consistent():
    z_ob, z_fl = 0.30 - CAM_H, floor_z()
    xyz, rgb = cloud_of([
        ((1.0, 0.0, z_ob), GREY), ((1.0, 0.1, z_ob), GREY),
        ((1.0, 0.2, z_fl), RED), ((1.0, 0.3, z_fl), GREY),
        ((20.0, 0.0, z_ob), GREY), ((math.nan, 0.0, 0.0), GREY)])
    s = process_cloud(xyz, rgb, CLOUD, CAM_H).stats
    assert (s.n_input, s.n_used, s.n_obstacle, s.n_floor) == (6, 4, 2, 2)
    assert sum(s.sheet_counts.values()) + s.n_ambiguous <= s.n_floor


def test_empty_cloud():
    res = process_cloud(np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8), CLOUD, CAM_H)
    assert res.obstacle_xy.shape == (0, 2)
    assert set(res.sheet_xy) == set(COLOURS)
    assert res.stats.n_input == 0


def test_inputs_are_not_modified():
    xyz, rgb = cloud_of([((1.0, 0.0, floor_z()), RED), ((1.0, 0.0, 0.2), GREY)])
    xyz0, rgb0 = xyz.copy(), rgb.copy()
    process_cloud(xyz, rgb, dataclasses.replace(CLOUD, stride=2), CAM_H)
    assert np.array_equal(xyz, xyz0) and np.array_equal(rgb, rgb0)


def test_results_are_float64_and_two_columns():
    xyz, rgb = cloud_of([((1.0, 0.0, floor_z()), RED), ((1.0, 0.0, 0.2), GREY)])
    res = process_cloud(xyz.astype(np.float32), rgb, CLOUD, CAM_H)
    assert res.obstacle_xy.dtype == np.float64 and res.obstacle_xy.shape[1] == 2
    assert res.sheet_xy['red'].dtype == np.float64


@pytest.mark.parametrize('xyz, rgb', [
    (np.zeros((3, 2)), np.zeros((3, 3), dtype=np.uint8)),
    (np.zeros((3, 3)), np.zeros((3, 4), dtype=np.uint8)),
    (np.zeros((3, 3)), np.zeros((2, 3), dtype=np.uint8)),
    (np.zeros((3, 3)), np.zeros((3, 3), dtype=np.float32)),
])
def test_bad_shapes_and_types_are_rejected(xyz, rgb):
    with pytest.raises(ValueError):
        process_cloud(xyz, rgb, CLOUD, CAM_H)


@pytest.mark.parametrize('height', [0.0, -0.1, math.nan, math.inf])
def test_bad_camera_height_is_rejected(height):
    xyz, rgb = cloud_of([((1.0, 0.0, 0.0), GREY)])
    with pytest.raises(ValueError):
        process_cloud(xyz, rgb, CLOUD, height)


def test_large_cloud_runs_quickly_enough_for_a_node_callback():
    import time
    rng = np.random.default_rng(3)
    n = 1_000_000                                   # about one ZED2 HD720 frame
    xyz = rng.uniform(-6, 6, size=(n, 3))
    rgb = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)
    start = time.perf_counter()
    process_cloud(xyz, rgb, CFG.cloud, CAM_H)       # shipped stride of 4
    assert time.perf_counter() - start < 2.0
