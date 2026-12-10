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

"""
Angle, quaternion and 2D rigid-transform helpers (no ROS imports).

Conventions used everywhere in the package:

* Angles are radians.  ``wrap_angle`` returns values in [-pi, pi].
* Quaternions are ordered (x, y, z, w), as in ROS messages.
* ``Rigid2D`` is the transform ``T_parent_child``.  ``T.apply(p)`` takes a
  point ``p`` written in the child frame and returns it in the parent frame.
* Only ``ValueError`` is raised here.  These functions sit on hot paths and
  the nodes that call them add the file or topic context.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

__all__ = [
    'Pose2D',
    'Rigid2D',
    'angle_diff',
    'matrix_from_transform',
    'nearest_quarter_turn',
    'quaternion_from_yaw',
    'wrap_angle',
    'yaw_from_quaternion',
]

_TWO_PI = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi

# A quaternion shorter than this is treated as "not set".  ROS messages
# default to (0, 0, 0, 0), so an all-zero value usually means a missing field.
_MIN_QUATERNION_NORM = 1e-9

# Largest distance from 1.0 accepted for the length of (cos, sin).
_MAX_ROTATION_NORM_ERROR = 1e-6


# ------------------------------------------------------------------ angles

def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """
    Wrap an angle, or an array of angles, into [-pi, pi].

    A Python or numpy float gives a Python float.  Anything else is treated
    as an array and gives an array of the same shape.  NaN and infinity give
    NaN.  At the boundary, pi and -pi are the same angle and either may be
    returned.
    """
    if isinstance(angle, (int, float)):
        return math.pi - ((math.pi - float(angle)) % _TWO_PI)
    values = np.asarray(angle, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        wrapped = math.pi - np.mod(math.pi - values, _TWO_PI)
    return float(wrapped) if wrapped.ndim == 0 else wrapped


def angle_diff(a: float | np.ndarray, b: float | np.ndarray) -> float | np.ndarray:
    """Return the signed shortest rotation from ``b`` to ``a``, in [-pi, pi]."""
    return wrap_angle(a - b)


def nearest_quarter_turn(angle: float) -> tuple[int, float]:
    """
    Round an angle to the nearest multiple of 90 degrees.

    Returns ``(k, residual)``: ``k`` is in 0..3 (the number of quarter turns)
    and ``residual`` is the leftover angle, in [-pi/4, pi/4], so that
    ``angle == k * pi/2 + residual`` up to full turns.  Exact ties round up.
    Raises ``ValueError`` for NaN or infinity.
    """
    if not math.isfinite(angle):
        raise ValueError(f'angle must be finite, got {angle!r}')
    k = math.floor(angle / _HALF_PI + 0.5)
    return k % 4, float(wrap_angle(angle - k * _HALF_PI))


# ------------------------------------------------------------- quaternions

def _unit_quaternion(x: float, y: float, z: float, w: float) -> tuple[float, float, float, float]:
    """Return the quaternion scaled to length 1, or raise ValueError."""
    norm = math.hypot(x, y, z, w)
    if not math.isfinite(norm) or norm < _MIN_QUATERNION_NORM:
        raise ValueError(
            f'quaternion (x, y, z, w) = ({x!r}, {y!r}, {z!r}, {w!r}) has zero or '
            'non-finite length; an all-zero quaternion usually means an '
            'uninitialised message')
    return x / norm, y / norm, z / norm, w / norm


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """
    Return the yaw (rotation about z) of a quaternion, in (-pi, pi].

    The quaternion need not have length 1.  Roll and pitch are ignored, so a
    robot that is slightly tilted still gives its heading.  Raises
    ``ValueError`` for an all-zero or non-finite quaternion.
    """
    x, y, z, w = _unit_quaternion(x, y, z, w)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quaternion_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    """Return the (x, y, z, w) quaternion for a rotation of ``yaw`` about z."""
    if not math.isfinite(yaw):
        raise ValueError(f'yaw must be finite, got {yaw!r}')
    half = 0.5 * yaw
    return 0.0, 0.0, math.sin(half), math.cos(half)


def _float_vector(values: Sequence[float] | np.ndarray, size: int, name: str) -> np.ndarray:
    """Return values as a float64 vector of the given size, or raise ValueError."""
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (size,):
        raise ValueError(f'{name} must have {size} elements, got shape {vector.shape}')
    return vector


def matrix_from_transform(
    translation: Sequence[float] | np.ndarray,
    quaternion: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """
    Build the 4x4 matrix of a 3D transform, e.g. from a TF lookup.

    ``translation`` is (x, y, z) and ``quaternion`` is (x, y, z, w).  The
    quaternion is normalised first.  Multiplying a column vector
    ``[x, y, z, 1]`` by the matrix moves it from the child frame to the
    parent frame.  Raises ``ValueError`` for a wrong length, a non-finite
    value or an all-zero quaternion.
    """
    t = _float_vector(translation, 3, 'translation')
    q = _float_vector(quaternion, 4, 'quaternion')
    if not np.all(np.isfinite(t)):
        raise ValueError(f'translation must be finite, got {t.tolist()!r}')
    x, y, z, w = _unit_quaternion(*q.tolist())

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    matrix = np.eye(4)
    matrix[0, :3] = (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy))
    matrix[1, :3] = (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx))
    matrix[2, :3] = (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy))
    matrix[:3, 3] = t
    return matrix


# ------------------------------------------------------------------- poses

@dataclass(frozen=True)
class Pose2D:
    """A position (x, y) in metres and a heading ``yaw`` in radians."""

    x: float
    y: float
    yaw: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.x) and math.isfinite(self.y) and math.isfinite(self.yaw)):
            raise ValueError(
                f'Pose2D needs finite values, got x={self.x!r}, y={self.y!r}, yaw={self.yaw!r}')

    def normalised(self) -> Pose2D:
        """Return the same pose with ``yaw`` wrapped into [-pi, pi]."""
        return Pose2D(self.x, self.y, wrap_angle(self.yaw))

    def to_rigid(self) -> Rigid2D:
        """Return the transform from this pose's frame to its parent frame."""
        return Rigid2D.from_yaw(self.yaw, self.x, self.y)


@dataclass(frozen=True, init=False)
class Rigid2D:
    """
    A 2D rotation followed by a translation: the transform ``T_parent_child``.

    The rotation is stored as ``(cos, sin)`` of its angle, which keeps
    composition cheap, and makes quarter turns exact.  Build one with
    ``from_yaw``, ``from_quarter_turns`` or ``identity``.  The values are
    checked on creation: all finite, and ``(cos, sin)`` of length 1 within
    1e-6 (small drift is removed).
    """

    cos: float
    sin: float
    tx: float
    ty: float

    # Makes ``T @ numpy_array`` raise a clear TypeError.  Without this, numpy
    # takes over the operator and fails with a confusing shape error.
    # Points are transformed with ``T.apply(points)``.
    __array_ufunc__ = None

    def __init__(self, *, cos: float, sin: float, tx: float, ty: float) -> None:
        """
        Store the rotation and translation, then check them.

        Inputs:  cos, sin of the rotation angle; tx, ty the translation in
                 metres.  Keyword-only, so cos and sin cannot be swapped by
                 a positional call.
        Errors:  TypeError for a positional call; ValueError as described
                 in the class docstring.

        Written by hand because ``dataclass(kw_only=True)`` needs Python
        3.10 and Foxy runs 3.8.  The dataclass still provides ``__eq__``,
        ``__hash__``, ``__repr__`` and the frozen ``__setattr__``.
        """
        object.__setattr__(self, 'cos', cos)
        object.__setattr__(self, 'sin', sin)
        object.__setattr__(self, 'tx', tx)
        object.__setattr__(self, 'ty', ty)
        self._check()

    def _check(self) -> None:
        """Check all values are finite and (cos, sin) has length 1; remove small drift."""
        values = (self.cos, self.sin, self.tx, self.ty)
        if not all(math.isfinite(v) for v in values):
            raise ValueError(
                'Rigid2D needs finite values, got cos={!r}, sin={!r}, tx={!r}, ty={!r}'.format(
                    *values))
        norm = math.hypot(self.cos, self.sin)
        if abs(norm - 1.0) > _MAX_ROTATION_NORM_ERROR:
            raise ValueError(
                f'Rigid2D rotation (cos, sin) = ({self.cos!r}, {self.sin!r}) '
                f'has length {norm!r}, expected 1')
        if norm != 1.0:
            object.__setattr__(self, 'cos', self.cos / norm)
            object.__setattr__(self, 'sin', self.sin / norm)

    # -- constructors

    @classmethod
    def identity(cls) -> Rigid2D:
        """Return the transform that changes nothing."""
        return cls(cos=1.0, sin=0.0, tx=0.0, ty=0.0)

    @classmethod
    def from_yaw(cls, yaw: float, tx: float = 0.0, ty: float = 0.0) -> Rigid2D:
        """Return the rotation by ``yaw`` radians followed by the translation (tx, ty)."""
        return cls(cos=math.cos(yaw), sin=math.sin(yaw), tx=tx, ty=ty)

    @classmethod
    def from_quarter_turns(cls, k: int, tx: float = 0.0, ty: float = 0.0) -> Rigid2D:
        """
        Return a rotation by ``k`` quarter turns (90 degrees each), exactly.

        Cosine and sine are exactly 0, 1 or -1, so rotating a point by a
        multiple of 90 degrees adds no rounding error.  ``k`` may be any
        integer, including negative.
        """
        cos, sin = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(k) % 4]
        return cls(cos=cos, sin=sin, tx=tx, ty=ty)

    # -- properties

    @property
    def yaw(self) -> float:
        """Return the rotation angle in (-pi, pi]."""
        return math.atan2(self.sin, self.cos)

    def to_pose(self) -> Pose2D:
        """Return the pose of the child frame's origin in the parent frame."""
        return Pose2D(self.tx, self.ty, self.yaw)

    def as_matrix(self) -> np.ndarray:
        """Return the 3x3 homogeneous matrix."""
        return np.array([
            [self.cos, -self.sin, self.tx],
            [self.sin, self.cos, self.ty],
            [0.0, 0.0, 1.0],
        ])

    # -- operations

    def apply(self, points: Sequence[float] | np.ndarray) -> np.ndarray:
        """
        Move points from the child frame to the parent frame.

        ``points`` has shape ``(..., 2)``: a single point ``(2,)``, a list of
        points ``(N, 2)``, or any other leading shape, including empty.
        Returns a new float64 array of the same shape and never changes the
        input.  NaN or infinite points stay NaN or infinite; filter them
        before this call if that matters.  Raises ``ValueError`` if the last
        axis is not of length 2.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim < 1 or pts.shape[-1] != 2:
            raise ValueError(f'points must have shape (..., 2), got {pts.shape}')
        out = np.empty(pts.shape, dtype=np.float64)
        x = pts[..., 0]
        y = pts[..., 1]
        out[..., 0] = self.cos * x - self.sin * y + self.tx
        out[..., 1] = self.sin * x + self.cos * y + self.ty
        return out

    def apply_pose(self, pose: Pose2D) -> Pose2D:
        """Move a pose from the child frame to the parent frame."""
        x, y = self.apply((pose.x, pose.y))
        return Pose2D(float(x), float(y), wrap_angle(pose.yaw + self.yaw))

    def inverse(self) -> Rigid2D:
        """Return the transform that undoes this one (``T_child_parent``)."""
        return Rigid2D(
            cos=self.cos,
            sin=-self.sin,
            tx=-(self.cos * self.tx + self.sin * self.ty),
            ty=self.sin * self.tx - self.cos * self.ty,
        )

    def compose(self, other: Rigid2D) -> Rigid2D:
        """
        Return the transform that applies ``other`` first, then this one.

        ``a.compose(b).apply(p)`` equals ``a.apply(b.apply(p))``.  The result
        is renormalised, so long chains do not drift.
        """
        return Rigid2D(
            cos=self.cos * other.cos - self.sin * other.sin,
            sin=self.sin * other.cos + self.cos * other.sin,
            tx=self.cos * other.tx - self.sin * other.ty + self.tx,
            ty=self.sin * other.tx + self.cos * other.ty + self.ty,
        )

    def __matmul__(self, other: object) -> Rigid2D:
        if not isinstance(other, Rigid2D):
            return NotImplemented
        return self.compose(other)
