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

"""Tests for mapping_package.cloud_msg."""

import array
import math
import struct

from mapping_package.cloud_msg import FLOAT32, xyz_from_cloud_fields
import numpy as np
import pytest

# The ZED 2i layout: x, y, z, rgb, each float32, 16 bytes per point.
ZED_FIELDS = [('x', 0, FLOAT32), ('y', 4, FLOAT32), ('z', 8, FLOAT32), ('rgb', 12, FLOAT32)]
FLOAT64 = 8


def pack(points, *, width, height, point_step=16, pad=0, big=False):
    """Pack (x, y, z) tuples as ZED-style PointCloud2 bytes; ``pad`` bytes end each row."""
    fmt = ('>' if big else '<') + 'ffff' + 'x' * (point_step - 16)
    rows = []
    for r in range(height):
        row = b''.join(struct.pack(fmt, x, y, z, 0.0)
                       for x, y, z in points[r * width:(r + 1) * width])
        rows.append(row + b'\0' * pad)
    return b''.join(rows), width * point_step + pad


def read(data, *, width, height, row_step, point_step=16, fields=ZED_FIELDS, big=False):
    """Call xyz_from_cloud_fields with the usual keyword set."""
    return xyz_from_cloud_fields(
        data, width=width, height=height, point_step=point_step, row_step=row_step,
        fields=fields, is_bigendian=big)


POINTS = [(1.0, 2.0, 3.0), (-0.5, 0.25, 0.125), (4.0, -1.0, 0.0),
          (0.0, 0.0, -2.0), (7.5, 8.5, 9.5), (-3.0, -3.0, -3.0)]


# ------------------------------------------------------------------ reading

def test_reads_zed_layout_row_by_row():
    data, row_step = pack(POINTS, width=3, height=2)
    xyz = read(data, width=3, height=2, row_step=row_step)
    assert xyz.dtype == np.float64
    assert xyz.shape == (6, 3)
    np.testing.assert_array_equal(xyz, np.array(POINTS))


def test_row_padding_is_skipped():
    data, row_step = pack(POINTS, width=3, height=2, pad=8)
    np.testing.assert_array_equal(read(data, width=3, height=2, row_step=row_step),
                                  np.array(POINTS))


def test_big_endian():
    data, row_step = pack(POINTS, width=6, height=1, big=True)
    np.testing.assert_array_equal(
        read(data, width=6, height=1, row_step=row_step, big=True), np.array(POINTS))


def test_wider_point_step():
    data, row_step = pack(POINTS, width=2, height=3, point_step=32)
    np.testing.assert_array_equal(
        read(data, width=2, height=3, row_step=row_step, point_step=32), np.array(POINTS))


def test_nan_points_are_kept():
    data, row_step = pack([(math.nan, math.nan, math.nan), (1.0, 2.0, 3.0)], width=2, height=1)
    xyz = read(data, width=2, height=1, row_step=row_step)
    assert np.isnan(xyz[0]).all()
    assert xyz[1].tolist() == [1.0, 2.0, 3.0]


def test_field_order_in_list_does_not_matter():
    data, row_step = pack(POINTS[:2], width=2, height=1)
    xyz = read(data, width=2, height=1, row_step=row_step, fields=list(reversed(ZED_FIELDS)))
    np.testing.assert_array_equal(xyz, np.array(POINTS[:2]))


def test_four_value_field_with_count_one_is_accepted():
    fields = [(name, off, dt, 1) for name, off, dt in ZED_FIELDS]
    data, row_step = pack(POINTS[:1], width=1, height=1)
    assert read(data, width=1, height=1, row_step=row_step, fields=fields).tolist() == [
        [1.0, 2.0, 3.0]]


@pytest.mark.parametrize('wrap', [bytes, bytearray, lambda b: array.array('B', b),
                                  lambda b: np.frombuffer(b, dtype=np.uint8), list])
def test_accepts_common_data_types(wrap):
    data, row_step = pack(POINTS, width=3, height=2)
    np.testing.assert_array_equal(read(wrap(data), width=3, height=2, row_step=row_step),
                                  np.array(POINTS))


def test_result_is_a_copy():
    raw = bytearray(pack(POINTS[:1], width=1, height=1)[0])
    xyz = read(raw, width=1, height=1, row_step=16)
    raw[0:4] = struct.pack('<f', 99.0)
    assert xyz[0, 0] == 1.0


@pytest.mark.parametrize('width, height', [(0, 5), (5, 0), (0, 0)])
def test_empty_cloud(width, height):
    xyz = read(b'', width=width, height=height, row_step=width * 16)
    assert xyz.shape == (0, 3)


def test_full_zed_size_cloud():
    n = 320 * 180
    data = np.arange(n * 4, dtype='<f4').tobytes()
    xyz = read(data, width=320, height=180, row_step=320 * 16)
    assert xyz.shape == (n, 3)
    assert xyz[-1].tolist() == [4 * n - 4, 4 * n - 3, 4 * n - 2]


# ------------------------------------------------------------------- errors

@pytest.mark.parametrize('missing', ['x', 'y', 'z'])
def test_missing_field_is_rejected(missing):
    fields = [f for f in ZED_FIELDS if f[0] != missing]
    with pytest.raises(ValueError, match=f"no '{missing}' field"):
        read(b'\0' * 16, width=1, height=1, row_step=16, fields=fields)


def test_non_float32_field_is_rejected():
    fields = [('x', 0, FLOAT64), ('y', 8, FLOAT64), ('z', 16, FLOAT64)]
    with pytest.raises(ValueError, match='must be one float32'):
        read(b'\0' * 24, width=1, height=1, row_step=24, point_step=24, fields=fields)


def test_field_count_above_one_is_rejected():
    fields = [('x', 0, FLOAT32, 3), ('y', 4, FLOAT32), ('z', 8, FLOAT32)]
    with pytest.raises(ValueError, match='count 3'):
        read(b'\0' * 16, width=1, height=1, row_step=16, fields=fields)


def test_malformed_field_tuple_is_rejected():
    with pytest.raises(ValueError, match='name, offset, datatype'):
        read(b'\0' * 16, width=1, height=1, row_step=16, fields=[('x', 0)])


def test_field_outside_point_is_rejected():
    fields = [('x', 0, FLOAT32), ('y', 4, FLOAT32), ('z', 14, FLOAT32)]
    with pytest.raises(ValueError, match='does not fit'):
        read(b'\0' * 16, width=1, height=1, row_step=16, fields=fields)


def test_short_data_is_rejected():
    data, row_step = pack(POINTS, width=3, height=2)
    with pytest.raises(ValueError, match='need at least 96'):
        read(data[:-1], width=3, height=2, row_step=row_step)


def test_row_step_below_row_size_is_rejected():
    with pytest.raises(ValueError, match='row_step'):
        read(b'\0' * 64, width=2, height=2, row_step=16)


@pytest.mark.parametrize('bad', [-1, 1.5, True, None, '3'])
def test_bad_sizes_are_rejected(bad):
    with pytest.raises(ValueError, match='width must be a non-negative integer'):
        read(b'', width=bad, height=1, row_step=16)
