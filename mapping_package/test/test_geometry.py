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

"""Tests for mapping_package.geometry."""

import dataclasses
import math
import warnings

from mapping_package.geometry import (
    angle_diff,
    matrix_from_transform,
    nearest_quarter_turn,
    Pose2D,
    quaternion_from_yaw,
    Rigid2D,
    wrap_angle,
    yaw_from_quaternion,
)
import numpy as np
import pytest

PI = math.pi


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def random_rigid(rng):
    yaw, tx, ty = rng.uniform(-PI, PI), rng.uniform(-5, 5), rng.uniform(-5, 5)
    return Rigid2D.from_yaw(yaw, tx, ty)


def quaternion_multiply(a, b):
    """Hamilton product of two (x, y, z, w) quaternions."""
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


# ------------------------------------------------------------- wrap_angle

@pytest.mark.parametrize('angle, expected', [
    (0.0, 0.0),
    (0.5, 0.5),
    (-0.5, -0.5),
    (PI / 2, PI / 2),
    (3 * PI / 2, -PI / 2),
    (-3 * PI / 2, PI / 2),
    (2 * PI, 0.0),
    (-2 * PI, 0.0),
    (2 * PI + 0.1, 0.1),
    (-2 * PI - 0.1, -0.1),
    (7, 7 - 2 * PI),
])
def test_wrap_angle_known_values(angle, expected):
    assert wrap_angle(angle) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize('angle', [PI, -PI, 3 * PI, -3 * PI])
def test_wrap_angle_boundary_is_pi_or_minus_pi(angle):
    assert abs(wrap_angle(angle)) == pytest.approx(PI, abs=1e-12)


def test_wrap_angle_stays_in_range_and_keeps_the_same_direction(rng):
    angles = rng.uniform(-1000, 1000, 10_000)
    wrapped = wrap_angle(angles)
    assert np.all(wrapped >= -PI) and np.all(wrapped <= PI)
    assert np.allclose(np.sin(wrapped), np.sin(angles), atol=1e-9)
    assert np.allclose(np.cos(wrapped), np.cos(angles), atol=1e-9)


def test_wrap_angle_tiny_values_stay_in_range():
    for angle in (1e-20, -1e-20, PI + 1e-15, -PI - 1e-15):
        assert -PI <= wrap_angle(angle) <= PI


def test_wrap_angle_scalar_returns_python_float():
    assert type(wrap_angle(1.0)) is float
    assert type(wrap_angle(1)) is float
    assert type(wrap_angle(np.float64(1.0))) is float
    assert type(wrap_angle(np.float32(1.0))) is float


def test_wrap_angle_array_keeps_shape_and_matches_scalar():
    angles = np.array([[0.0, 4.0], [-4.0, 10.0]])
    wrapped = wrap_angle(angles)
    assert wrapped.shape == (2, 2)
    expected = [[wrap_angle(v) for v in row] for row in angles.tolist()]
    assert np.allclose(wrapped, expected)


def test_wrap_angle_accepts_lists_and_empty_arrays():
    assert wrap_angle([0.0, 4.0]).shape == (2,)
    assert wrap_angle(np.empty(0)).shape == (0,)


def test_wrap_angle_does_not_change_its_input():
    angles = np.array([4.0, -4.0])
    wrap_angle(angles)
    assert angles.tolist() == [4.0, -4.0]


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
def test_wrap_angle_non_finite_gives_nan_without_warning(bad):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert math.isnan(wrap_angle(bad))
        assert math.isnan(wrap_angle(np.float64(bad)))
        assert np.isnan(wrap_angle(np.array([bad]))).all()


def test_wrap_angle_huge_value_does_not_crash():
    assert -PI <= wrap_angle(1e15) <= PI


# -------------------------------------------------------------- angle_diff

def test_angle_diff_takes_the_short_way_round():
    assert angle_diff(-PI + 0.1, PI - 0.1) == pytest.approx(0.2)
    assert angle_diff(PI - 0.1, -PI + 0.1) == pytest.approx(-0.2)


def test_angle_diff_of_equal_angles_is_zero():
    assert angle_diff(1.0, 1.0) == 0.0
    assert angle_diff(1.0, 1.0 + 2 * PI) == pytest.approx(0.0, abs=1e-12)


def test_angle_diff_works_on_arrays():
    diff = angle_diff(np.array([0.1, -3.0]), np.array([-0.1, 3.0]))
    assert diff == pytest.approx([0.2, 2 * PI - 6.0])


# -------------------------------------------------------- nearest_quarter_turn

@pytest.mark.parametrize('angle, k, residual', [
    (0.0, 0, 0.0),
    (0.1, 0, 0.1),
    (-0.1, 0, -0.1),
    (PI / 2, 1, 0.0),
    (PI / 2 + 0.1, 1, 0.1),
    (PI / 2 - 0.1, 1, -0.1),
    (PI, 2, 0.0),
    (-PI / 2, 3, 0.0),
    (-PI / 2 - 0.1, 3, -0.1),
    (2 * PI + 0.05, 0, 0.05),
    (-PI + 0.05, 2, 0.05),
    (PI / 4, 1, -PI / 4),
])
def test_nearest_quarter_turn_known_values(angle, k, residual):
    got_k, got_residual = nearest_quarter_turn(angle)
    assert got_k == k
    assert got_residual == pytest.approx(residual, abs=1e-12)


def test_nearest_quarter_turn_properties(rng):
    for angle in rng.uniform(-50, 50, 2000):
        k, residual = nearest_quarter_turn(angle)
        assert k in (0, 1, 2, 3)
        assert isinstance(k, int)
        assert abs(residual) <= PI / 4 + 1e-12
        assert angle_diff(angle, k * PI / 2 + residual) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
def test_nearest_quarter_turn_rejects_non_finite(bad):
    with pytest.raises(ValueError, match='finite'):
        nearest_quarter_turn(bad)


# --------------------------------------------------------- quaternions

def test_quaternion_from_yaw_known_values():
    assert quaternion_from_yaw(0.0) == (0.0, 0.0, 0.0, 1.0)
    x, y, z, w = quaternion_from_yaw(PI / 2)
    assert (x, y) == (0.0, 0.0)
    assert z == pytest.approx(math.sqrt(0.5))
    assert w == pytest.approx(math.sqrt(0.5))
    assert quaternion_from_yaw(PI)[2] == pytest.approx(1.0)


def test_quaternion_from_yaw_has_unit_length(rng):
    for yaw in rng.uniform(-10, 10, 200):
        assert math.hypot(*quaternion_from_yaw(yaw)) == pytest.approx(1.0)


def test_yaw_round_trip(rng):
    for yaw in rng.uniform(-PI, PI, 1000):
        recovered = yaw_from_quaternion(*quaternion_from_yaw(yaw))
        assert angle_diff(recovered, yaw) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize('yaw', [0.0, PI / 2, -PI / 2, PI, -PI, 2 * PI, 0.3])
def test_yaw_round_trip_special_angles(yaw):
    recovered = yaw_from_quaternion(*quaternion_from_yaw(yaw))
    assert angle_diff(recovered, yaw) == pytest.approx(0.0, abs=1e-12)


def test_yaw_from_quaternion_ignores_length():
    q = quaternion_from_yaw(0.7)
    scaled = tuple(5.0 * v for v in q)
    assert yaw_from_quaternion(*scaled) == pytest.approx(0.7)


def test_yaw_from_quaternion_ignores_pitch_and_roll():
    yaw, pitch, roll = 0.8, 0.1, -0.05
    q_yaw = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    q_pitch = (0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2))
    q_roll = (math.sin(roll / 2), 0.0, 0.0, math.cos(roll / 2))
    q = quaternion_multiply(quaternion_multiply(q_yaw, q_pitch), q_roll)
    assert yaw_from_quaternion(*q) == pytest.approx(yaw, abs=1e-12)


def test_yaw_from_quaternion_rejects_all_zero():
    with pytest.raises(ValueError, match='uninitialised'):
        yaw_from_quaternion(0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize('q', [
    (float('nan'), 0.0, 0.0, 1.0),
    (0.0, float('inf'), 0.0, 1.0),
    (0.0, 0.0, 0.0, float('nan')),
    (1e-12, 0.0, 0.0, 0.0),
])
def test_yaw_from_quaternion_rejects_bad_values(q):
    with pytest.raises(ValueError, match='quaternion'):
        yaw_from_quaternion(*q)


def test_yaw_from_quaternion_handles_huge_components():
    assert yaw_from_quaternion(0.0, 0.0, 1e200, 1e200) == pytest.approx(PI / 2)


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_quaternion_from_yaw_rejects_non_finite(bad):
    with pytest.raises(ValueError, match='finite'):
        quaternion_from_yaw(bad)


# --------------------------------------------------------------- Pose2D

def test_pose2d_stores_values():
    pose = Pose2D(1.0, 2.0, 0.5)
    assert (pose.x, pose.y, pose.yaw) == (1.0, 2.0, 0.5)


def test_pose2d_is_immutable_and_hashable():
    pose = Pose2D(1.0, 2.0, 0.5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        pose.x = 3.0
    assert pose == Pose2D(1.0, 2.0, 0.5)
    assert len({pose, Pose2D(1.0, 2.0, 0.5)}) == 1


@pytest.mark.parametrize('args', [
    (float('nan'), 0.0, 0.0),
    (0.0, float('inf'), 0.0),
    (0.0, 0.0, float('-inf')),
])
def test_pose2d_rejects_non_finite_values(args):
    with pytest.raises(ValueError, match='finite'):
        Pose2D(*args)


def test_pose2d_normalised_wraps_yaw_only():
    pose = Pose2D(1.0, 2.0, 7.0).normalised()
    assert (pose.x, pose.y) == (1.0, 2.0)
    assert pose.yaw == pytest.approx(7.0 - 2 * PI)


def test_pose2d_to_rigid_and_back():
    pose = Pose2D(1.0, -2.0, 0.6)
    back = pose.to_rigid().to_pose()
    assert (back.x, back.y) == (1.0, -2.0)
    assert back.yaw == pytest.approx(0.6)


# --------------------------------------------------------------- Rigid2D

def test_identity_returns_equal_points_in_a_new_array():
    points = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = Rigid2D.identity().apply(points)
    assert np.array_equal(out, points)
    assert out is not points
    assert not np.shares_memory(out, points)


def test_from_yaw_rotates_then_translates():
    t = Rigid2D.from_yaw(PI / 2, 10.0, 20.0)
    assert t.apply((1.0, 0.0)) == pytest.approx([10.0, 21.0])
    assert t.apply((0.0, 1.0)) == pytest.approx([9.0, 20.0])


def test_from_yaw_yaw_property_round_trip(rng):
    for yaw in rng.uniform(-PI, PI, 200):
        assert angle_diff(Rigid2D.from_yaw(yaw).yaw, yaw) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize('k, expected', [
    (0, [1.0, 0.0]),
    (1, [0.0, 1.0]),
    (2, [-1.0, 0.0]),
    (3, [0.0, -1.0]),
    (4, [1.0, 0.0]),
    (-1, [0.0, -1.0]),
    (-3, [0.0, 1.0]),
    (101, [0.0, 1.0]),
])
def test_from_quarter_turns_is_exact(k, expected):
    out = Rigid2D.from_quarter_turns(k).apply((1.0, 0.0))
    assert out.tolist() == expected  # exact, no tolerance


def test_from_quarter_turns_with_translation_is_exact():
    out = Rigid2D.from_quarter_turns(1, 2.0, 3.0).apply([[1.0, 0.0], [0.0, 1.0]])
    assert out.tolist() == [[2.0, 4.0], [1.0, 3.0]]


def test_from_quarter_turns_agrees_with_from_yaw():
    for k in range(4):
        exact = Rigid2D.from_quarter_turns(k, 1.0, 2.0)
        approx = Rigid2D.from_yaw(k * PI / 2, 1.0, 2.0)
        assert exact.cos == pytest.approx(approx.cos, abs=1e-12)
        assert exact.sin == pytest.approx(approx.sin, abs=1e-12)


@pytest.mark.parametrize('shape', [(2,), (1, 2), (5, 2), (0, 2), (3, 4, 2)])
def test_apply_keeps_the_input_shape(shape, rng):
    points = rng.uniform(-1, 1, shape)
    out = random_rigid(rng).apply(points)
    assert out.shape == shape
    assert out.dtype == np.float64


def test_apply_matches_matrix_multiplication(rng):
    t = random_rigid(rng)
    points = rng.uniform(-5, 5, (100, 2))
    homogeneous = np.hstack([points, np.ones((100, 1))])
    expected = (t.as_matrix() @ homogeneous.T).T[:, :2]
    assert np.allclose(t.apply(points), expected, atol=1e-12)


def test_apply_accepts_ints_lists_and_tuples():
    t = Rigid2D.from_quarter_turns(1, 1.0, 1.0)
    assert t.apply([1, 0]).tolist() == [1.0, 2.0]
    assert t.apply(((1, 0), (0, 1))).tolist() == [[1.0, 2.0], [0.0, 1.0]]


def test_apply_does_not_change_its_input(rng):
    points = rng.uniform(-1, 1, (10, 2))
    before = points.copy()
    random_rigid(rng).apply(points)
    assert np.array_equal(points, before)


def test_apply_works_on_non_contiguous_input(rng):
    points = rng.uniform(-1, 1, (10, 4))[:, ::2]
    assert not points.flags['C_CONTIGUOUS']
    t = random_rigid(rng)
    assert np.allclose(t.apply(points), t.apply(np.ascontiguousarray(points)))


@pytest.mark.parametrize('bad', [5.0, (1.0, 2.0, 3.0), [[1.0, 2.0, 3.0]], np.empty((3, 0))])
def test_apply_rejects_wrong_shapes(bad):
    with pytest.raises(ValueError, match='shape'):
        Rigid2D.identity().apply(bad)


def test_apply_lets_nan_through():
    out = Rigid2D.from_yaw(0.3, 1.0, 1.0).apply([[float('nan'), 0.0], [1.0, 1.0]])
    assert np.isnan(out[0]).any()
    assert np.isfinite(out[1]).all()


def test_inverse_undoes_the_transform(rng):
    for _ in range(100):
        t = random_rigid(rng)
        points = rng.uniform(-5, 5, (20, 2))
        assert np.allclose(t.inverse().apply(t.apply(points)), points, atol=1e-12)
        assert np.allclose(t.apply(t.inverse().apply(points)), points, atol=1e-12)


def test_inverse_of_inverse_is_the_original(rng):
    t = random_rigid(rng)
    twice = t.inverse().inverse()
    assert (twice.cos, twice.sin, twice.tx, twice.ty) == pytest.approx(
        (t.cos, t.sin, t.tx, t.ty), abs=1e-12)


def test_compose_applies_other_first(rng):
    a, b = random_rigid(rng), random_rigid(rng)
    points = rng.uniform(-5, 5, (20, 2))
    assert np.allclose(a.compose(b).apply(points), a.apply(b.apply(points)), atol=1e-12)
    assert not np.allclose(a.compose(b).apply(points), b.compose(a).apply(points))


def test_compose_is_associative(rng):
    a, b, c = random_rigid(rng), random_rigid(rng), random_rigid(rng)
    points = rng.uniform(-5, 5, (20, 2))
    left = a.compose(b).compose(c).apply(points)
    right = a.compose(b.compose(c)).apply(points)
    assert np.allclose(left, right, atol=1e-12)


def test_compose_with_inverse_gives_identity(rng):
    t = random_rigid(rng)
    ident = t.compose(t.inverse())
    assert (ident.cos, ident.sin, ident.tx, ident.ty) == pytest.approx(
        (1.0, 0.0, 0.0, 0.0), abs=1e-12)


def test_matmul_operator_is_compose(rng):
    a, b = random_rigid(rng), random_rigid(rng)
    assert a @ b == a.compose(b)


def test_matmul_with_other_types_is_a_type_error():
    with pytest.raises(TypeError):
        Rigid2D.identity() @ np.eye(2)


def test_long_compose_chain_does_not_drift():
    step = Rigid2D.from_yaw(0.001, 0.0001, 0.0)
    t = Rigid2D.identity()
    for _ in range(100_000):
        t = t.compose(step)
    assert math.hypot(t.cos, t.sin) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize('kwargs', [
    dict(cos=float('nan'), sin=0.0, tx=0.0, ty=0.0),
    dict(cos=1.0, sin=0.0, tx=float('inf'), ty=0.0),
    dict(cos=1.0, sin=0.0, tx=0.0, ty=float('nan')),
])
def test_rigid2d_rejects_non_finite_values(kwargs):
    with pytest.raises(ValueError, match='finite'):
        Rigid2D(**kwargs)


@pytest.mark.parametrize('cos, sin', [(2.0, 0.0), (0.0, 0.0), (0.5, 0.5), (1.001, 0.0)])
def test_rigid2d_rejects_rotation_that_is_not_unit_length(cos, sin):
    with pytest.raises(ValueError, match='length'):
        Rigid2D(cos=cos, sin=sin, tx=0.0, ty=0.0)


def test_rigid2d_removes_tiny_drift():
    t = Rigid2D(cos=1.0 + 1e-9, sin=0.0, tx=0.0, ty=0.0)
    assert t.cos == pytest.approx(1.0, abs=1e-15)


def test_rigid2d_from_yaw_rejects_non_finite_yaw():
    with pytest.raises(ValueError, match='finite'):
        Rigid2D.from_yaw(float('nan'))


def test_rigid2d_needs_keyword_arguments_and_is_immutable():
    with pytest.raises(TypeError):
        Rigid2D(1.0, 0.0, 0.0, 0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        Rigid2D.identity().tx = 1.0


def test_apply_pose_adds_yaw_and_wraps():
    t = Rigid2D.from_yaw(3.0, 1.0, 2.0)
    moved = t.apply_pose(Pose2D(0.0, 0.0, 1.0))
    assert (moved.x, moved.y) == pytest.approx((1.0, 2.0))
    assert moved.yaw == pytest.approx(4.0 - 2 * PI)


def test_apply_pose_is_consistent_with_apply():
    t = Rigid2D.from_yaw(0.4, 1.0, -1.0)
    pose = Pose2D(2.0, 3.0, 0.1)
    moved = t.apply_pose(pose)
    assert (moved.x, moved.y) == pytest.approx(tuple(t.apply((2.0, 3.0))))
    assert moved.yaw == pytest.approx(0.5)


def test_as_matrix_layout():
    matrix = Rigid2D.from_quarter_turns(1, 2.0, 3.0).as_matrix()
    assert matrix.tolist() == [[0.0, -1.0, 2.0], [1.0, 0.0, 3.0], [0.0, 0.0, 1.0]]


def test_to_pose_reports_the_child_origin_and_heading():
    pose = Rigid2D.from_yaw(0.5, 1.0, 2.0).to_pose()
    assert (pose.x, pose.y) == (1.0, 2.0)
    assert pose.yaw == pytest.approx(0.5)


# ------------------------------------------------ matrix_from_transform

def test_matrix_identity():
    assert np.array_equal(matrix_from_transform((0, 0, 0), (0, 0, 0, 1)), np.eye(4))


def test_matrix_places_translation_in_last_column():
    matrix = matrix_from_transform((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))
    assert matrix[:3, 3].tolist() == [1.0, 2.0, 3.0]
    assert matrix[3].tolist() == [0.0, 0.0, 0.0, 1.0]


def test_matrix_rotation_about_z_moves_x_axis_to_y_axis():
    matrix = matrix_from_transform((0, 0, 0), quaternion_from_yaw(PI / 2))
    assert matrix @ [1.0, 0.0, 0.0, 1.0] == pytest.approx([0.0, 1.0, 0.0, 1.0], abs=1e-12)


def test_matrix_rotation_about_x_matches_known_matrix():
    q = (math.sin(PI / 4), 0.0, 0.0, math.cos(PI / 4))
    expected = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    assert matrix_from_transform((0, 0, 0), q)[:3, :3] == pytest.approx(
        np.array(expected, dtype=float), abs=1e-12)


def test_matrix_matches_rigid2d_for_a_planar_transform(rng):
    for yaw in rng.uniform(-PI, PI, 50):
        tx, ty = rng.uniform(-3, 3, 2)
        matrix = matrix_from_transform((tx, ty, 0.0), quaternion_from_yaw(yaw))
        planar = Rigid2D.from_yaw(yaw, tx, ty).as_matrix()
        assert matrix[np.ix_([0, 1], [0, 1])] == pytest.approx(planar[:2, :2], abs=1e-12)
        assert matrix[:2, 3] == pytest.approx(planar[:2, 2], abs=1e-12)


def test_matrix_rotation_is_a_proper_rotation_for_random_quaternions(rng):
    for _ in range(200):
        q = rng.normal(size=4)
        rotation = matrix_from_transform((0, 0, 0), q)[:3, :3]
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)


def test_matrix_normalises_the_quaternion():
    q = quaternion_from_yaw(0.9)
    unit = matrix_from_transform((1, 2, 3), q)
    scaled = matrix_from_transform((1, 2, 3), tuple(7.0 * v for v in q))
    assert np.allclose(unit, scaled, atol=1e-12)


def test_matrix_accepts_numpy_and_returns_float64_4x4():
    matrix = matrix_from_transform(np.array([1, 2, 3]), np.array([0, 0, 0, 1]))
    assert matrix.shape == (4, 4)
    assert matrix.dtype == np.float64


@pytest.mark.parametrize('translation, quaternion, match', [
    ((1.0, 2.0), (0.0, 0.0, 0.0, 1.0), 'translation'),
    ((1.0, 2.0, 3.0), (0.0, 0.0, 1.0), 'quaternion'),
    (((1.0, 2.0, 3.0),), (0.0, 0.0, 0.0, 1.0), 'translation'),
    ((float('nan'), 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 'translation'),
    ((0.0, float('inf'), 0.0), (0.0, 0.0, 0.0, 1.0), 'translation'),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 'quaternion'),
    ((0.0, 0.0, 0.0), (float('nan'), 0.0, 0.0, 1.0), 'quaternion'),
])
def test_matrix_rejects_bad_input(translation, quaternion, match):
    with pytest.raises(ValueError, match=match):
        matrix_from_transform(translation, quaternion)
