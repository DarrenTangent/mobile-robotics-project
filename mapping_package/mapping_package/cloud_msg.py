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
Read x, y, z out of the raw bytes of a ``sensor_msgs/PointCloud2``.

The node passes the message fields in as plain values, so this module needs
no ROS import and is tested without ROS.  It replaces ``sensor_msgs_py``,
which is not available on ROS 2 Foxy (unverified: check with
``apt-cache policy ros-foxy-sensor-msgs-py`` on the Jetson).

Only float32 x, y, z fields are supported; that is what the ZED 2i
publishes (x, y, z, rgb float32 at offsets 0, 4, 8, 12, point_step 16).
Invalid depth stays NaN; ``process_cloud`` drops those points.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    'FLOAT32',
    'xyz_from_cloud_fields',
]

# sensor_msgs/PointField datatype code for float32.
FLOAT32 = 7

_XYZ = ('x', 'y', 'z')


def xyz_from_cloud_fields(
    data: Any,
    *,
    width: int,
    height: int,
    point_step: int,
    row_step: int,
    fields: Sequence[Sequence[Any]],
    is_bigendian: bool,
) -> np.ndarray:
    """
    Return the x, y, z of every point in a PointCloud2 as a float64 array.

    Inputs
        data: the message's ``data`` (bytes, bytearray, array.array('B'),
              a uint8 numpy array, or a list of ints).
        width, height, point_step, row_step, is_bigendian: the message
              fields of the same name.
        fields: one ``(name, offset, datatype)`` or
              ``(name, offset, datatype, count)`` per PointField.
    Outputs
        float64 array (width * height, 3), rows in message order (row by
        row).  NaN points are kept.  The input is never changed.
    Errors
        ValueError if x, y or z is missing or not a single float32, a field
        does not fit inside ``point_step``, the sizes are inconsistent, or
        ``data`` is shorter than the sizes say.
    """
    width, height = _count(width, 'width'), _count(height, 'height')
    point_step, row_step = _count(point_step, 'point_step'), _count(row_step, 'row_step')
    offsets = _xyz_offsets(fields, point_step)
    if row_step < width * point_step:
        raise ValueError(
            f'row_step ({row_step}) is less than width * point_step ({width * point_step})')

    buf = _as_bytes(data)
    if width == 0 or height == 0:
        return np.empty((0, 3), dtype=np.float64)
    needed = (height - 1) * row_step + width * point_step
    if buf.size < needed:
        raise ValueError(f'data has {buf.size} bytes, the sizes need at least {needed}')

    # A strided view per field: no copy until the float64 stack below.
    dtype = np.dtype('>f4' if is_bigendian else '<f4')
    columns = [
        np.ndarray(shape=(height, width), dtype=dtype, buffer=buf,
                   offset=offset, strides=(row_step, point_step))
        for offset in offsets
    ]
    return np.stack([c.reshape(-1) for c in columns], axis=1).astype(np.float64)


def _count(value: Any, name: str) -> int:
    """Return value as a non-negative int, or raise ValueError naming it."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'{name} must be a non-negative integer, got {value!r}')
    return int(value)


def _xyz_offsets(fields: Sequence[Sequence[Any]], point_step: int) -> list[int]:
    """Return the byte offsets of x, y, z, checking each is one float32 inside a point."""
    by_name = {}
    for field in fields:
        if len(field) not in (3, 4):
            raise ValueError(f'a field must be (name, offset, datatype[, count]), got {field!r}')
        by_name[str(field[0])] = field
    offsets = []
    for name in _XYZ:
        if name not in by_name:
            raise ValueError(f'the cloud has no {name!r} field (fields: {sorted(by_name)})')
        field = by_name[name]
        offset, datatype = _count(field[1], f'{name} offset'), field[2]
        count = field[3] if len(field) == 4 else 1
        if datatype != FLOAT32 or count != 1:
            raise ValueError(
                f'field {name!r} must be one float32 (datatype {FLOAT32}), '
                f'got datatype {datatype!r}, count {count!r}')
        if offset + 4 > point_step:
            raise ValueError(
                f'field {name!r} at offset {offset} does not fit in point_step {point_step}')
        offsets.append(offset)
    return offsets


def _as_bytes(data: Any) -> np.ndarray:
    """Return data as a flat uint8 array, without a copy when it supports the buffer protocol."""
    try:
        return np.frombuffer(data, dtype=np.uint8)
    except TypeError:
        return np.asarray(data, dtype=np.uint8).reshape(-1)
