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

"""Tests for mapping_package.io_utils."""

import hashlib
import io
import math
import os
from pathlib import Path

import numpy as np
import pytest
from mapping_package.errors import DataFileError
from mapping_package.grid import LogOddsGrid
from mapping_package.io_utils import (
    RAW_GRID_FORMAT_VERSION,
    RawGrid,
    array_sha256,
    atomic_write_bytes,
    file_sha256,
    load_raw_grid,
    load_yaml,
    plain,
    save_raw_grid,
    save_yaml,
)


def make_grid(center=(0.0, 0.0)):
    grid = LogOddsGrid(
        resolution_m=0.1, half_size_m=2.0, p_hit=0.7, p_miss=0.4,
        p_min=0.12, p_max=0.97, center_xy=center)
    grid.integrate_scan((0.05, 0.05), np.array([[1.05, 0.05], [0.05, 1.45]]),
                        max_range_m=5.0)
    return grid


def rewrite_npz(path, **changes):
    """Re-save an npz with some keys replaced (None removes the key)."""
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    with open(path, 'wb') as handle:
        np.savez_compressed(handle, **data)


# ---------------------------------------------------------------- hashes

def test_file_sha256_known_value(tmp_path):
    f = tmp_path / 'a.bin'
    f.write_bytes(b'abc')
    assert file_sha256(f) == hashlib.sha256(b'abc').hexdigest()


def test_file_sha256_missing_file(tmp_path):
    with pytest.raises(DataFileError) as info:
        file_sha256(tmp_path / 'nope.bin')
    assert 'nope.bin' in str(info.value)


def test_array_sha256_ignores_memory_layout_and_dtype_width():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert array_sha256(a) == array_sha256(np.asfortranarray(a))
    assert array_sha256(a) == array_sha256(a.astype(np.float64))


def test_array_sha256_changes_with_one_value():
    a = np.zeros((4, 4), dtype=np.float32)
    b = a.copy()
    b[2, 1] = 1e-3
    assert array_sha256(a) != array_sha256(b)


# ---------------------------------------------------------------- writing

def test_atomic_write_creates_parents_and_replaces(tmp_path):
    target = tmp_path / 'deep' / 'er' / 'out.bin'
    atomic_write_bytes(target, b'one')
    assert target.read_bytes() == b'one'
    atomic_write_bytes(target, b'two')
    assert target.read_bytes() == b'two'
    assert [p.name for p in target.parent.iterdir()] == ['out.bin']


def test_atomic_write_failure_leaves_no_temp_file(tmp_path):
    blocker = tmp_path / 'blocker'
    blocker.write_bytes(b'x')
    with pytest.raises(DataFileError):
        atomic_write_bytes(blocker / 'child.bin', b'data')  # parent is a file
    assert [p.name for p in tmp_path.iterdir()] == ['blocker']


def test_atomic_write_keeps_old_file_when_replace_fails(tmp_path, monkeypatch):
    target = tmp_path / 'out.bin'
    target.write_bytes(b'old')

    def boom(src, dst):
        raise OSError('disk full')

    monkeypatch.setattr(os, 'replace', boom)
    with pytest.raises(DataFileError):
        atomic_write_bytes(target, b'new')
    assert target.read_bytes() == b'old'
    assert [p.name for p in tmp_path.iterdir()] == ['out.bin']


# ---------------------------------------------------------------- plain / YAML

def test_plain_converts_numpy_tuples_and_paths():
    data = {'a': np.float32(1.5), 'b': (1, 2), 'c': np.arange(3),
            'd': Path('/x/y'), 1: np.int64(7), 'e': [np.bool_(True), None]}
    out = plain(data)
    assert out == {'a': 1.5, 'b': [1, 2], 'c': [0, 1, 2], 'd': '/x/y',
                   '1': 7, 'e': [True, None]}
    assert type(out['a']) is float
    assert type(out['1']) is int


def test_plain_rejects_unknown_types():
    with pytest.raises(TypeError, match='set'):
        plain({1, 2})


def test_yaml_round_trip_keeps_order(tmp_path):
    f = tmp_path / 'sub' / 'landmarks.yaml'
    data = {'zebra': 1, 'apple': [np.float64(0.5), (1, 2)], 'mid': {'k': 'v'}}
    save_yaml(f, data)
    assert list(load_yaml(f)) == ['zebra', 'apple', 'mid']
    assert load_yaml(f) == {'zebra': 1, 'apple': [0.5, [1, 2]], 'mid': {'k': 'v'}}


def test_save_yaml_rejects_unsupported_data(tmp_path):
    f = tmp_path / 'bad.yaml'
    with pytest.raises(DataFileError) as info:
        save_yaml(f, {'x': object()})
    assert 'bad.yaml' in str(info.value)
    assert not f.exists()


def test_load_yaml_missing_and_invalid(tmp_path):
    with pytest.raises(DataFileError):
        load_yaml(tmp_path / 'missing.yaml')
    bad = tmp_path / 'bad.yaml'
    bad.write_text('a: [1, 2\nb: }', encoding='utf-8')
    with pytest.raises(DataFileError) as info:
        load_yaml(bad)
    assert 'bad.yaml' in str(info.value)
    assert 'hint' in str(info.value).lower()


def test_load_yaml_empty_file_is_none(tmp_path):
    f = tmp_path / 'empty.yaml'
    f.write_text('', encoding='utf-8')
    assert load_yaml(f) is None


def test_load_yaml_binary_file(tmp_path):
    f = tmp_path / 'bin.yaml'
    f.write_bytes(b'\xff\xfe\x00\x80')
    with pytest.raises(DataFileError):
        load_yaml(f)


# ---------------------------------------------------------------- raw grid

def test_raw_grid_round_trip_is_exact(tmp_path):
    grid = make_grid(center=(1.25, -0.5))
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, grid, frame_id='odom')
    raw = load_raw_grid(f)
    assert isinstance(raw, RawGrid)
    assert np.array_equal(raw.log_odds, grid.log_odds)
    assert raw.log_odds.dtype == np.float32
    assert raw.frame_id == 'odom'
    assert raw.resolution_m == grid.resolution_m
    assert raw.half_size_m == grid.half_size_m
    assert raw.origin_xy == grid.origin_xy
    assert (raw.p_hit, raw.p_miss, raw.p_min, raw.p_max) == grid.model

    rebuilt = raw.to_grid()
    assert np.array_equal(rebuilt.log_odds, grid.log_odds)
    assert rebuilt.size == grid.size
    assert rebuilt.origin_xy == pytest.approx(grid.origin_xy)
    assert rebuilt.center_xy == pytest.approx(grid.center_xy)
    assert rebuilt.model == grid.model


def test_rebuilt_grid_keeps_integrating_like_the_original(tmp_path):
    grid = make_grid()
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, grid, frame_id='odom')
    rebuilt = load_raw_grid(f).to_grid()
    scan = np.array([[-1.05, 0.05]])
    grid.integrate_scan((0.05, 0.05), scan, max_range_m=5.0)
    rebuilt.integrate_scan((0.05, 0.05), scan, max_range_m=5.0)
    assert np.array_equal(rebuilt.log_odds, grid.log_odds)


def test_raw_grid_file_has_exactly_the_documented_keys_and_no_start_pose(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    with np.load(f, allow_pickle=False) as archive:
        keys = set(archive.files)
    assert keys == {
        'log_odds', 'log_odds_sha256', 'format_version', 'frame_id',
        'resolution_m', 'half_size_m', 'origin_x', 'origin_y',
        'p_hit', 'p_miss', 'p_min', 'p_max'}
    assert not any('start' in k or 'pose' in k for k in keys)


def test_save_raw_grid_overwrites_and_trims_frame_id(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    save_raw_grid(f, make_grid(), frame_id='  map  ')
    assert load_raw_grid(f).frame_id == 'map'
    assert [p.name for p in tmp_path.iterdir()] == ['raw_grid.npz']


@pytest.mark.parametrize('frame', ['', '   ', None, 5])
def test_save_raw_grid_rejects_bad_frame_id(tmp_path, frame):
    with pytest.raises(ValueError):
        save_raw_grid(tmp_path / 'g.npz', make_grid(), frame_id=frame)


def test_load_raw_grid_missing_file(tmp_path):
    with pytest.raises(DataFileError) as info:
        load_raw_grid(tmp_path / 'raw_grid.npz')
    assert 'raw_grid.npz' in str(info.value)


def test_load_raw_grid_rejects_non_archive(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    f.write_bytes(b'this is not a zip file at all')
    with pytest.raises(DataFileError) as info:
        load_raw_grid(f)
    assert 'premap_builder' in str(info.value)


def test_load_raw_grid_rejects_truncated_file(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    f.write_bytes(f.read_bytes()[:200])
    with pytest.raises(DataFileError):
        load_raw_grid(f)


def test_load_raw_grid_refuses_pickled_objects(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    buffer = io.BytesIO()
    np.savez(buffer, evil=np.array([{'a': 1}], dtype=object))
    f.write_bytes(buffer.getvalue())
    with pytest.raises(DataFileError):
        load_raw_grid(f)


def test_load_raw_grid_reports_every_missing_and_extra_key(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    rewrite_npz(f, p_hit=None, frame_id=None, start_pose=np.zeros(3))
    with pytest.raises(DataFileError) as info:
        load_raw_grid(f)
    text = str(info.value)
    assert "missing key 'p_hit'" in text
    assert "missing key 'frame_id'" in text
    assert "unexpected key 'start_pose'" in text
    assert text.count('\n') >= 3


def test_load_raw_grid_rejects_other_format_version(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    rewrite_npz(f, format_version=np.array(RAW_GRID_FORMAT_VERSION + 1))
    with pytest.raises(DataFileError) as info:
        load_raw_grid(f)
    assert 'different version' in str(info.value)


def test_load_raw_grid_detects_edited_log_odds(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    grid = make_grid()
    save_raw_grid(f, grid, frame_id='odom')
    edited = np.array(grid.log_odds)
    edited[10, 10] += 0.5
    rewrite_npz(f, log_odds=edited)
    with pytest.raises(DataFileError) as info:
        load_raw_grid(f)
    assert 'hash' in str(info.value)


def test_load_raw_grid_rejects_non_square_array(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    rewrite_npz(f, log_odds=np.zeros((4, 5), dtype=np.float32))
    with pytest.raises(DataFileError) as info:
        load_raw_grid(f)
    assert 'square' in str(info.value)


def test_load_raw_grid_rejects_metadata_that_does_not_fit_the_array(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    rewrite_npz(f, resolution_m=np.array(0.2))  # array is sized for 0.1
    with pytest.raises(DataFileError) as info:
        load_raw_grid(f)
    assert 'valid grid' in str(info.value)


@pytest.mark.parametrize('key', ['p_hit', 'p_miss', 'half_size_m'])
def test_load_raw_grid_rejects_nonsense_metadata(tmp_path, key):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    rewrite_npz(f, **{key: np.array(math.nan)})
    with pytest.raises(DataFileError):
        load_raw_grid(f)


def test_load_raw_grid_rejects_array_valued_scalar(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    rewrite_npz(f, p_hit=np.array([0.7, 0.7]))
    with pytest.raises(DataFileError) as info:
        load_raw_grid(f)
    assert 'single value' in str(info.value)


def test_raw_grid_compares_by_identity_not_by_array_equality(tmp_path):
    f = tmp_path / 'raw_grid.npz'
    save_raw_grid(f, make_grid(), frame_id='odom')
    a, b = load_raw_grid(f), load_raw_grid(f)
    assert a != b  # no ambiguous-truth-value error from comparing arrays
    assert a == a
