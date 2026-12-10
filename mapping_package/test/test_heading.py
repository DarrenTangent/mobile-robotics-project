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

"""Tests for mapping_package.heading, on synthetic walls."""

import dataclasses
import math
from pathlib import Path

from mapping_package.config import load_mapping_config
from mapping_package.geometry import Rigid2D
from mapping_package.heading import (
    axis_sharpness, court_axis, EVENT_LOCKED, EVENT_RECOVERED, EVENT_UNLOCKED, HeadingCorrector)
import numpy as np
import pytest

_LOADED = load_mapping_config(Path(__file__).resolve().parent.parent / 'config' / 'mapping.yaml')
# Heading correction is off in the shipped mapping.yaml (it hurt on the real
# court); these tests turn it on with the values it was tuned with.
CFG = dataclasses.replace(_LOADED, heading=dataclasses.replace(
    _LOADED.heading, search_yaw_deg=2.0, relock_frames=30))
HEADING = CFG.heading
BIN = CFG.grid.resolution_m


def _rectangle(yaw_deg=0.0, size=(10.2, 6.25), step=0.05, origin=(-0.5, -0.4)):
    """Return points on a rectangle's outline, turned by ``yaw_deg`` about the origin."""
    x, y = size
    corners = np.array([(0, 0), (x, 0), (x, y), (0, y)]) + origin
    out = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        span = float(np.hypot(*(b - a)))
        out.append(a + np.outer(np.arange(0.0, span, step) / span, b - a))
    return Rigid2D.from_yaw(math.radians(yaw_deg)).apply(np.concatenate(out))


def _turn_about(points, yaw_deg, pivot):
    pivot = np.asarray(pivot, dtype=np.float64)
    return Rigid2D.from_yaw(math.radians(yaw_deg)).apply(points - pivot) + pivot


# ---------------------------------------------------------------- court_axis

@pytest.mark.parametrize('yaw_deg', [0.0, 7.3, -30.0, 44.0])
def test_court_axis_finds_the_rectangle(yaw_deg):
    axis, contrast = court_axis(_rectangle(yaw_deg), BIN)
    off = (math.degrees(axis) - yaw_deg + 45.0) % 90.0 - 45.0
    assert abs(off) <= 0.1
    assert contrast > 1.0


def test_court_axis_in_a_window():
    points = _rectangle(3.0)
    axis, contrast = court_axis(points, BIN, centre=math.radians(2.0),
                                half_window=math.radians(2.0))
    assert math.degrees(axis) == pytest.approx(3.0, abs=0.1)
    assert contrast > HEADING.min_contrast


def test_scattered_points_have_no_clear_peak():
    points = np.random.default_rng(0).uniform(-5.0, 5.0, size=(3000, 2))
    _, contrast = court_axis(points, BIN, half_window=math.radians(2.0))
    assert contrast < HEADING.min_contrast


def test_repeated_points_count_once():
    # A tall wall gives many points at one x, y; they must not outweigh the
    # rest of the frame.
    points = _rectangle(5.0)
    column = np.repeat([[2.0, 2.37]], 5000, axis=0)
    yaws = np.radians([0.0, 5.0])
    a = axis_sharpness(points, yaws, BIN)
    b = axis_sharpness(np.vstack([points, column]), yaws, BIN)
    assert b[1] > b[0]
    assert b[1] / b[0] == pytest.approx(a[1] / a[0], rel=0.05)


def test_empty_points():
    assert axis_sharpness(np.zeros((0, 2)), np.zeros(3), BIN).tolist() == [0.0, 0.0, 0.0]


# ---------------------------------------------------------- HeadingCorrector

def _lock(corrector, points=None, camera=(0.0, 0.0)):
    """Feed the same frame until the corrector locks; return the steps."""
    points = _rectangle() if points is None else points
    steps = []
    for _ in range(HEADING.lock_frames + 1):
        steps.append(corrector.correct(points, np.asarray(camera, dtype=np.float64))[2])
    assert corrector.axis_deg is not None
    return steps


def test_axis_is_set_from_pooled_frames_that_agree():
    corrector = HeadingCorrector(HEADING, BIN)
    points = _rectangle(12.0)
    for _ in range(HEADING.lock_frames):
        out, _, step = corrector.correct(points, np.zeros(2))
        assert not step.turned
        assert corrector.axis_deg is None
        np.testing.assert_array_equal(out, points)
    # The next pooled estimate agrees with the previous one: lock.
    _, _, step = corrector.correct(points, np.zeros(2))
    assert step.event == EVENT_LOCKED
    assert not step.turned
    assert corrector.axis_deg == pytest.approx(12.0, abs=0.1)
    assert corrector.correction == Rigid2D.identity()


def test_one_bad_early_frame_does_not_set_the_axis():
    # On the real court one sparse early frame set the axis 26 degrees off.
    corrector = HeadingCorrector(HEADING, BIN)
    corrector.correct(_rectangle(-26.0)[::8], np.zeros(2))
    for _ in range(HEADING.lock_frames + 1):
        corrector.correct(_rectangle(), np.zeros(2))
    assert corrector.axis_deg == pytest.approx(0.0, abs=0.2)


def test_lock_frames_one_locks_on_the_second_frame():
    corrector = HeadingCorrector(dataclasses.replace(HEADING, lock_frames=1), BIN)
    corrector.correct(_rectangle(12.0), np.zeros(2))
    assert corrector.axis_deg is None
    _, _, step = corrector.correct(_rectangle(12.0), np.zeros(2))
    assert step.event == EVENT_LOCKED


def test_wrong_lock_that_never_turns_is_dropped_and_found_again():
    corrector = HeadingCorrector(HEADING, BIN)
    _lock(corrector, _rectangle(-26.0))
    events = []
    while EVENT_LOCKED not in events:
        _, _, step = corrector.correct(_rectangle(), np.zeros(2))
        assert not step.turned
        events.append(step.event)
        assert len(events) <= HEADING.relock_frames + HEADING.lock_frames + 1
    assert events.index(EVENT_UNLOCKED) == HEADING.relock_frames - 1
    assert corrector.axis_deg == pytest.approx(0.0, abs=0.2)
    assert corrector.correction == Rigid2D.identity()


def test_error_past_the_window_is_recovered_after_relock_frames():
    corrector = HeadingCorrector(HEADING, BIN)
    camera = np.array([3.0, 2.0])
    _lock(corrector, camera=camera)
    # A small drift is followed, so the lock is known to be good.
    _, _, step = corrector.correct(_turn_about(_rectangle(), 1.0, camera), camera)
    assert step.turned
    # A sudden 6 degree error, past the 2 degree window.
    for k in range(HEADING.relock_frames):
        frame = corrector.correction.apply(_turn_about(_rectangle(), 6.5, camera))
        _, _, step = corrector.correct(frame, corrector.correction.apply(camera))
        if k < HEADING.relock_frames - 1:
            assert not step.turned
    assert step.event == EVENT_RECOVERED
    assert math.degrees(corrector.correction.yaw) == pytest.approx(-6.5, abs=0.15)
    # Back to ordinary tracking.
    frame = corrector.correction.apply(_turn_about(_rectangle(), 6.5, camera))
    _, _, step = corrector.correct(frame, corrector.correction.apply(camera))
    assert step.turned and step.event == ''


def test_zero_relock_frames_never_relocks():
    corrector = HeadingCorrector(dataclasses.replace(HEADING, relock_frames=0), BIN)
    _lock(corrector, _rectangle(-26.0))
    for _ in range(100):
        _, _, step = corrector.correct(_rectangle(), np.zeros(2))
        assert step.event == ''
    assert corrector.axis_deg == pytest.approx(-26.0, abs=0.2)


def test_heading_error_is_corrected_about_the_camera():
    corrector = HeadingCorrector(HEADING, BIN)
    _lock(corrector)
    camera = np.array([3.0, 2.0])
    drifted = _turn_about(_rectangle(), 1.5, camera)
    out, new_camera, step = corrector.correct(drifted, camera)
    assert step.turned
    assert step.turn_deg == pytest.approx(-1.5 * HEADING.gain, abs=0.1)
    np.testing.assert_allclose(new_camera, camera, atol=1e-9)
    assert math.degrees(corrector.correction.yaw) == pytest.approx(step.turn_deg)
    # The corrected frame is closer to the true rectangle.
    true = _rectangle()
    assert np.abs(out - true).max() < np.abs(drifted - true).max()


def test_constant_drift_converges():
    corrector = HeadingCorrector(HEADING, BIN)
    _lock(corrector)
    camera = np.array([4.0, 3.0])
    for _ in range(10):
        # Odom stays 1.5 degrees off; the running correction is applied first.
        frame = corrector.correction.apply(_turn_about(_rectangle(), 1.5, camera))
        corrector.correct(frame, corrector.correction.apply(camera))
    assert math.degrees(corrector.correction.yaw) == pytest.approx(-1.5, abs=0.15)


def test_error_outside_the_window_is_left_alone():
    corrector = HeadingCorrector(HEADING, BIN)
    _lock(corrector)
    drifted = _turn_about(_rectangle(), HEADING.search_yaw_deg + 3.0, (3.0, 2.0))
    _, _, step = corrector.correct(drifted, np.array([3.0, 2.0]))
    assert not step.turned


def test_few_points_are_left_alone():
    corrector = HeadingCorrector(HEADING, BIN)
    few = _rectangle()[:HEADING.min_points - 1]
    _, _, step = corrector.correct(few, np.zeros(2))
    assert not step.turned
    assert corrector.axis_deg is None


def test_zero_window_turns_it_off():
    corrector = HeadingCorrector(dataclasses.replace(HEADING, search_yaw_deg=0.0), BIN)
    for _ in range(HEADING.lock_frames + 1):
        corrector.correct(_rectangle(), np.zeros(2))
    _, _, step = corrector.correct(_turn_about(_rectangle(), 1.0, (3.0, 2.0)),
                                   np.array([3.0, 2.0]))
    assert not step.turned
    assert corrector.axis_deg is None
