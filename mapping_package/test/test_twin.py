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

"""Tests for mapping_package.twin, the simulated court and camera."""

import dataclasses
import math
from pathlib import Path
import time

from mapping_package.config import load_arena_config, load_mapping_config
from mapping_package.geometry import matrix_from_transform, yaw_from_quaternion
from mapping_package.premap import PremapRecorder
from mapping_package.twin import (
    court_corners, default_obstacles, DriftModel, lap_path, Prism, simulate, TwinCamera,
    TwinWorld)
from mapping_package.walls import fit_court_in_grid, occupied_points
import numpy as np
import pytest

CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config'
ARENA = load_arena_config(CONFIG_DIR / 'arena.yaml')
_LOADED = load_mapping_config(CONFIG_DIR / 'mapping.yaml')
# Heading correction is off in the shipped mapping.yaml (it hurt on the real
# court); these tests turn it on with the values it was tuned with.
SHIPPED = dataclasses.replace(_LOADED, heading=dataclasses.replace(
    _LOADED.heading, search_yaw_deg=2.0, relock_frames=30))
# A small camera keeps the tests fast; the shape of the cloud is the same.
SMALL = dataclasses.replace(TwinCamera().scaled(64, 36), noise_per_m2=0.0)


def _last(frames):
    last = None
    for last in frames:
        pass
    return last


# ----------------------------------------------------------------- world

def test_court_corners_follow_first_wall():
    short = court_corners(ARENA)
    np.testing.assert_allclose(short[2], (ARENA.court_width_m, ARENA.court_length_m))
    long_first = court_corners(dataclasses.replace(ARENA, first_wall='long'))
    np.testing.assert_allclose(long_first[2], (ARENA.court_length_m, ARENA.court_width_m))


def test_ray_hits_wall_at_its_distance():
    world = TwinWorld.from_arena(ARENA, glass_wall=None)
    # From the court centre, straight along +x, level: the wall at x = width.
    cx, cy = court_corners(ARENA)[2] / 2
    t = world.cast(np.array([cx, cy, 0.5]), np.array([[1.0, 0.0, 0.0]]))
    assert t[0] == pytest.approx(cx)


def test_ray_down_hits_floor():
    world = TwinWorld.from_arena(ARENA, glass_wall=None)
    t = world.cast(np.array([3.0, 3.0, 0.5]), np.array([[0.0, 0.0, -1.0]]))
    assert t[0] == pytest.approx(0.5)


def test_ray_passes_over_a_low_face():
    box = Prism.box(4.0, 3.0, 0.4, 0.4, height_m=0.3)
    world = TwinWorld.from_arena(ARENA, obstacles=[box], glass_wall=None)
    # At 1 m height the ray clears the 0.3 m box and reaches the wall.
    t = world.cast(np.array([1.0, 3.0, 1.0]), np.array([[1.0, 0.0, 0.0]]))
    assert t[0] == pytest.approx(court_corners(ARENA)[2][0] - 1.0)
    t_low = world.cast(np.array([1.0, 3.0, 0.1]), np.array([[1.0, 0.0, 0.0]]))
    assert t_low[0] == pytest.approx(4.0 - 0.2 - 1.0)


def test_glass_wall_lets_rays_through():
    solid = TwinWorld.from_arena(ARENA, glass_wall=None, clutter=())
    glass = TwinWorld.from_arena(ARENA, glass_wall=0, clutter=())
    # Wall 0 runs along y = 0; look straight down -y, level, from inside.
    origin = np.array([3.0, 2.0, 0.5])
    ray = np.array([[0.0, -1.0, 0.0]])
    assert solid.cast(origin, ray)[0] == pytest.approx(2.0)
    assert np.isinf(glass.cast(origin, ray)[0])


def test_default_clutter_sits_behind_the_glass():
    world = TwinWorld.from_arena(ARENA)          # glass wall 0, default clutter
    origin = np.array([0.15 * court_corners(ARENA)[1][0], 2.0, 0.5])
    t = world.cast(origin, np.array([[0.0, -1.0, 0.0]]))[0]
    assert 2.0 < t < 6.0


# ---------------------------------------------------------------- camera

def test_camera_rays_are_unit_and_forward():
    rays = TwinCamera().scaled(4, 2).ray_directions()
    assert rays.shape == (8, 3)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0)
    assert (rays[:, 0] > 0).all()


def test_principal_point_ray_looks_straight_ahead():
    cam = dataclasses.replace(TwinCamera().scaled(5, 3), cx=2.0, cy=1.0)
    rays = cam.ray_directions().reshape(3, 5, 3)
    np.testing.assert_allclose(rays[1, 2], (1.0, 0.0, 0.0))
    # Image right is body -y, image down is body -z.
    assert rays[1, 4, 1] < 0 and rays[2, 2, 2] < 0


def test_default_camera_matches_the_zed_camera_info():
    hfov, vfov = TwinCamera().field_of_view_deg()
    assert hfov == pytest.approx(66.2, abs=0.1)
    assert vfov == pytest.approx(40.3, abs=0.1)


def test_scaled_camera_keeps_the_field_of_view():
    full = TwinCamera()
    small = full.scaled(64, 36)
    np.testing.assert_allclose(small.field_of_view_deg(), full.field_of_view_deg(), atol=1.0)
    rays = full.ray_directions()
    left = math.degrees(np.arctan2(rays[:, 1], rays[:, 0]).max())
    assert left == pytest.approx(math.degrees(math.atan(full.cx / full.fx)), abs=1e-9)


# ------------------------------------------------------------------ path

def test_lap_starts_and_ends_in_the_start_zone():
    path = lap_path(ARENA, rate_hz=5.0)
    np.testing.assert_allclose(path[0, :2], (0.45, 0.35))
    assert np.hypot(*(path[-1, :2] - path[0, :2])) < 0.1


def test_lap_is_smooth_and_inside_the_court():
    speed, rate = 0.3, 5.0
    path = lap_path(ARENA, speed_mps=speed, rate_hz=rate)
    steps = np.hypot(*np.diff(path[:, :2], axis=0).T)
    assert steps.max() <= speed / rate + 1e-6
    turns = np.abs(np.angle(np.exp(1j * np.diff(path[:, 2]))))
    assert math.degrees(turns.max()) < 10.0
    far = court_corners(ARENA)[2]
    assert (path[:, :2] > 0.3).all() and (path[:, :2] < far - 0.3).all()


@pytest.mark.parametrize('start', ['red', 'yellow', 'blue', 'green'])
def test_lap_starts_in_any_zone(start):
    arena = dataclasses.replace(ARENA, premap_start_zone=start)
    corner = court_corners(arena)[arena.corner_zones_ccw.index(start)]
    path = lap_path(arena, rate_hz=2.0)
    assert np.hypot(*(path[0, :2] - corner)) < arena.zone_diagonal_m


# -------------------------------------------------------------- simulate

def test_no_drift_odometry_matches_truth():
    path = lap_path(ARENA, rate_hz=2.0)
    _, frames = simulate(TwinWorld.from_arena(ARENA), SMALL, path, rate_hz=2.0)
    # Odometry integrates chords between frames, so where a straight meets a
    # turn it cuts the corner by a few millimetres; rotations match exactly.
    for frame in frames:
        np.testing.assert_allclose(frame.odom_translation, frame.true_translation, atol=0.02)
        np.testing.assert_allclose(
            matrix_from_transform(frame.odom_translation, frame.odom_quaternion)[:3, :3],
            matrix_from_transform(frame.true_translation, frame.true_quaternion)[:3, :3],
            atol=1e-9)


def test_odom_starts_at_the_camera_with_its_tilt():
    path = lap_path(ARENA, rate_hz=2.0)
    t_map_odom, frames = simulate(TwinWorld.from_arena(ARENA), SMALL, path, rate_hz=2.0)
    first = next(frames)
    np.testing.assert_allclose(first.odom_translation, (0.0, 0.0, SMALL.height_m))
    rot = matrix_from_transform(first.odom_translation, first.odom_quaternion)[:3, :3]
    pitch_up = math.degrees(math.asin(rot[2, 0]))
    assert pitch_up == pytest.approx(SMALL.pitch_up_deg)
    assert yaw_from_quaternion(*first.odom_quaternion) == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose((t_map_odom.tx, t_map_odom.ty), path[0, :2])


def test_cloud_is_nan_outside_the_depth_limits():
    path = lap_path(ARENA, rate_hz=2.0)
    cam = dataclasses.replace(TwinCamera().scaled(64, 36), max_depth_m=4.0, noise_per_m2=0.0)
    _, frames = simulate(TwinWorld.from_arena(ARENA), cam, path, rate_hz=2.0)
    xyz = next(frames).xyz_camera
    assert xyz.shape == (64 * 36, 3)
    valid = np.isfinite(xyz).all(axis=1)
    assert valid.any() and not valid.all()
    assert (xyz[valid, 0] <= 4.0 + 1e-9).all() and (xyz[valid, 0] >= cam.min_depth_m).all()


def test_floor_points_land_on_the_floor():
    path = lap_path(ARENA, rate_hz=2.0)
    _, frames = simulate(TwinWorld.from_arena(ARENA, glass_wall=None), SMALL, path, rate_hz=2.0)
    frame = next(frames)
    m = matrix_from_transform(frame.true_translation, frame.true_quaternion)
    xyz = frame.xyz_camera[np.isfinite(frame.xyz_camera).all(axis=1)]
    world_z = xyz @ m[:3, :3].T[:, 2] + m[2, 3]
    assert world_z.min() == pytest.approx(0.0, abs=1e-6)


def test_run3_drift_is_in_the_observed_range():
    path = lap_path(ARENA, rate_hz=5.0)
    tiny = TwinCamera().scaled(4, 2)
    _, frames = simulate(TwinWorld.from_arena(ARENA), tiny, path, DriftModel.run3_like(),
                         rate_hz=5.0)
    last = _last(frames)
    yaw_err = math.degrees(yaw_from_quaternion(*last.odom_quaternion)
                           - yaw_from_quaternion(*last.true_quaternion))
    pos_err = math.hypot(last.odom_translation[0] - last.true_translation[0],
                         last.odom_translation[1] - last.true_translation[1])
    assert 6.0 < abs(yaw_err) < 15.0
    assert 0.5 < pos_err < 3.5


def test_same_seed_same_frames():
    path = lap_path(ARENA, rate_hz=1.0)[:5]
    world = TwinWorld.from_arena(ARENA)
    cam = TwinCamera().scaled(16, 9)
    a = [f.xyz_camera for f in simulate(world, cam, path, DriftModel.run3_like())[1]]
    b = [f.xyz_camera for f in simulate(world, cam, path, DriftModel.run3_like())[1]]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


# ---------------------------------------------------------- end to end

def _record(drift, rate=2.0, bad_first_frame=False):
    """
    Record one twin lap with the shipped config (160x90 camera, stride 1).

    ``bad_first_frame`` adds, before the lap, a sparse copy of the first
    frame turned 26 degrees, like the early frame that set the court axis
    wrong on the real court.
    """
    cfg = dataclasses.replace(
        SHIPPED,
        robot=dataclasses.replace(SHIPPED.robot, camera_height_m=SMALL.height_m),
        cloud=dataclasses.replace(SHIPPED.cloud, stride=1))
    world = TwinWorld.from_arena(ARENA, obstacles=default_obstacles(ARENA))
    cam = TwinCamera().scaled(160, 90)
    t_map_odom, frames = simulate(
        world, cam, lap_path(ARENA, rate_hz=rate), drift, rate_hz=rate)
    recorder = PremapRecorder(cfg)
    if bad_first_frame:
        frames = list(frames)
        c, s_ = math.cos(math.radians(26.0)), math.sin(math.radians(26.0))
        turn = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        first = frames[0]
        recorder.add_frame(first.xyz_camera[::6] @ turn.T, first.odom_translation,
                           first.odom_quaternion)
    for frame in frames:
        recorder.add_frame(frame.xyz_camera, frame.odom_translation, frame.odom_quaternion)
    return cfg, recorder, t_map_odom


def _obstacle_errors(fit, recorder, cfg):
    """Return the distance of each occupied cell well inside the court to the nearest obstacle."""
    points = fit.odom_to_map(occupied_points(recorder.grid, cfg.grid.p_occupied))
    x, y = court_corners(ARENA)[2]
    inside = ((points[:, 0] > 0.4) & (points[:, 0] < x - 0.4)
              & (points[:, 1] > 0.4) & (points[:, 1] < y - 0.4))
    points = points[inside]
    best = np.full(len(points), np.inf)
    for prism in default_obstacles(ARENA):
        polygon = np.asarray(prism.polygon)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            d = b - a
            t = np.clip(((points - a) @ d) / (d @ d), 0.0, 1.0)
            best = np.minimum(best, np.hypot(*(points - (a + t[:, None] * d)).T))
    return best


def test_heading_drift_is_removed_and_scale_measured():
    # Without the heading correction this drift fails the wall fit (two
    # walls not found).
    cfg, recorder, _ = _record(DriftModel.run3_like())
    assert recorder.totals().n_turned > 50
    fit = fit_court_in_grid(recorder.grid, ARENA, cfg)
    # run3_like has a 5 % distance scale error; part of it cancels on the lap.
    assert 1.02 < fit.scale < 1.06
    assert fit.walls[0].inferred
    errors = _obstacle_errors(fit, recorder, cfg)
    assert len(errors) > 100
    assert np.median(errors) < 0.15
    assert np.percentile(errors, 90) < 0.3


def test_one_bad_early_frame_does_not_stop_the_heading_correction():
    # With the axis set from one frame (before lock_frames), this left every
    # frame unturned and the wall fit failed, as on the real court.
    cfg, recorder, _ = _record(DriftModel.run3_like(), bad_first_frame=True)
    assert recorder.totals().n_turned > 50
    fit = fit_court_in_grid(recorder.grid, ARENA, cfg)
    assert 1.02 < fit.scale < 1.06


def test_true_odometry_gives_a_map_the_wall_fit_accepts():
    begin = time.perf_counter()
    cfg, recorder, t_map_odom = _record(DriftModel())
    print(f'twin lap of {recorder.totals().frames} frames: '
          f'{time.perf_counter() - begin:.1f} s')
    fit = fit_court_in_grid(recorder.grid, ARENA, cfg)
    # The glass wall is not seen, so it is inferred.
    assert fit.walls[0].inferred
    # Walls come out a few cm outward in the twin, so the scale is a little over 1.
    assert fit.scale == pytest.approx(1.0, abs=0.02)
    true_corners = t_map_odom.inverse().apply(court_corners(ARENA))
    for k, colour in enumerate(ARENA.corner_zones_ccw):
        assert np.hypot(*(np.array(fit.corners_odom[colour]) - true_corners[k])) < 0.15
    errors = _obstacle_errors(fit, recorder, cfg)
    assert np.median(errors) < 0.06
