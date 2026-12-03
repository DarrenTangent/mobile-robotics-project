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
File helpers shared by the premap tools: safe writes, hashes, YAML, raw grid.

What lives here
    * ``atomic_write_bytes``: write a file so a crash never leaves half a file.
    * ``array_sha256`` and ``file_sha256``: fingerprints used to tie the output
      files of one premap run together.
    * ``load_yaml`` and ``save_yaml``: YAML in and out, with ``DataFileError``.
    * ``RawGrid``, ``save_raw_grid`` and ``load_raw_grid``: the ``raw_grid.npz``
      file written by ``premap_builder`` and read by ``premap_process``.

``raw_grid.npz`` holds the log-odds array and the grid metadata, nothing else.
It deliberately has no start pose: the start position on competition day can
differ from where the premap run began, so the start pose is recorded only
when a run starts.

Pure Python and numpy, no ROS. Every failure is a ``DataFileError`` that names
the file and says what to try, except argument mistakes, which are plain
``ValueError`` as in the other library modules.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import os
import pickle
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mapping_package.errors import DataFileError
from mapping_package.grid import LogOddsGrid

__all__ = [
    'RAW_GRID_FORMAT_VERSION',
    'RawGrid',
    'array_sha256',
    'atomic_write_bytes',
    'file_sha256',
    'load_raw_grid',
    'load_yaml',
    'plain',
    'save_raw_grid',
    'save_yaml',
]

# Bump this whenever the keys or meaning of raw_grid.npz change. Old files are
# then rejected with a hint to re-run the premap builder.
RAW_GRID_FORMAT_VERSION = 1

# The exact keys stored in raw_grid.npz. A file with missing or extra keys is
# rejected, so a file from a different version of the code cannot slip through.
_RAW_KEYS = (
    'log_odds', 'log_odds_sha256', 'format_version', 'frame_id',
    'resolution_m', 'half_size_m', 'origin_x', 'origin_y',
    'p_hit', 'p_miss', 'p_min', 'p_max',
)

_READ_CHUNK_BYTES = 1 << 20


# ---------------------------------------------------------------- hashes

def array_sha256(array: np.ndarray) -> str:
    """
    Fingerprint the values of an array, independent of memory layout.

    Inputs:  any numeric numpy array.
    Outputs: 64 character lowercase hex string. Equal for arrays with the
             same shape-free float32 values, whatever their strides.
    """
    # Little-endian float32 bytes, so the hash is the same on every machine.
    data = np.ascontiguousarray(array, dtype='<f4').tobytes()
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    """
    Fingerprint a file on disk.

    Inputs:  path of an existing file.
    Outputs: 64 character lowercase hex string of the file bytes.
    Errors:  DataFileError if the file is missing or cannot be read.
    """
    path = Path(path)
    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as handle:
            # Read in chunks so a large file never sits fully in memory.
            for block in iter(lambda: handle.read(_READ_CHUNK_BYTES), b''):
                digest.update(block)
    except OSError as exc:
        raise _file_error('cannot read the file', path, exc) from exc
    return digest.hexdigest()


# ---------------------------------------------------------------- writing

def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """
    Write a file so readers see either the old file or the new one, never half.

    Inputs:  path to write (parent folders are created), bytes to store.
    Outputs: none. An existing file at path is replaced.
    Errors:  DataFileError if the folder or file cannot be written. No
             temporary file is left behind on failure.
    """
    path = Path(path)
    tmp_name = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Temporary file in the same folder, so the final rename stays on one
        # disk and is atomic.
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + '.', suffix='.tmp')
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    except OSError as exc:
        raise _file_error('cannot write the file', path, exc) from exc
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


# ---------------------------------------------------------------- YAML

def plain(value: Any) -> Any:
    """
    Convert a nested structure to types that YAML can store.

    Inputs:  dicts, lists, tuples, numpy scalars and arrays, paths, and the
             basic types None, bool, int, float and str.
    Outputs: the same structure using only dict, list, str, int, float, bool
             and None. Tuples and arrays become lists, numpy scalars become
             Python numbers, paths become strings, dict keys become strings.
    Errors:  TypeError for any other type, naming it.
    """
    # numpy scalars first: np.float64 is a float subclass, so the basic-type
    # check below would let it through unconverted.
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    raise TypeError(f'cannot store a {type(value).__name__} in YAML')


def load_yaml(path: str | Path) -> Any:
    """
    Read a YAML data file (landmarks.yaml, viewpoints.yaml, reports).

    Inputs:  path of an existing YAML file.
    Outputs: the parsed content: usually a dict, None for an empty file.
    Errors:  DataFileError if the file is missing, unreadable or not valid YAML.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        raise _file_error('cannot read the file', path, exc) from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise DataFileError(
            'the file is not valid YAML',
            hint='re-run the step that writes this file, or fix the syntax',
            file=path, detail=str(exc).replace('\n', ' '),
        ) from exc


def save_yaml(path: str | Path, data: Any) -> None:
    """
    Write a YAML data file, keeping key order, replacing any existing file.

    Inputs:  path to write, and data that ``plain`` accepts (numpy values and
             tuples are converted for you).
    Outputs: none.
    Errors:  DataFileError if the data holds an unsupported type or the file
             cannot be written.
    """
    path = Path(path)
    try:
        text = yaml.safe_dump(
            plain(data), sort_keys=False, default_flow_style=False,
            allow_unicode=True)
    except (TypeError, yaml.YAMLError) as exc:
        raise DataFileError(
            'the data cannot be written as YAML',
            hint='convert custom objects to dicts, lists, numbers or strings',
            file=path, detail=str(exc),
        ) from exc
    atomic_write_bytes(path, text.encode('utf-8'))


# ---------------------------------------------------------------- raw grid

@dataclasses.dataclass(frozen=True, eq=False)
class RawGrid:
    """
    The contents of ``raw_grid.npz``: log-odds plus the grid metadata.

    Fields
        log_odds:     array (size, size), indexed [iy, ix], float32.
        frame_id:     frame the grid is expressed in (odom during premapping).
        resolution_m: cell edge length in metres.
        half_size_m:  half size the grid was built with, in metres.
        origin_xy:    world position of the lower left corner of cell (0, 0).
        p_hit, p_miss, p_min, p_max: the update model the grid used.

    Instances compare by identity, because comparing the array fields with
    ``==`` is ambiguous. Compare ``log_odds`` with ``np.array_equal``.
    """

    log_odds: np.ndarray
    frame_id: str
    resolution_m: float
    half_size_m: float
    origin_xy: tuple[float, float]
    p_hit: float
    p_miss: float
    p_min: float
    p_max: float

    def to_grid(self) -> LogOddsGrid:
        """
        Rebuild a ``LogOddsGrid`` holding exactly these values.

        Inputs:  none.
        Outputs: a new grid with the same size, origin, model and log-odds.
        Errors:  ValueError if the stored metadata does not describe a valid grid.
        """
        # The constructor wants the centre, so derive it from the corner.
        n = int(self.log_odds.shape[0])
        extent = n * self.resolution_m
        centre = (self.origin_xy[0] + extent / 2.0, self.origin_xy[1] + extent / 2.0)
        grid = LogOddsGrid(
            resolution_m=self.resolution_m, half_size_m=self.half_size_m,
            p_hit=self.p_hit, p_miss=self.p_miss,
            p_min=self.p_min, p_max=self.p_max, center_xy=centre)
        grid.load_log_odds(self.log_odds)
        return grid


def save_raw_grid(path: str | Path, grid: LogOddsGrid, *, frame_id: str) -> None:
    """
    Write ``raw_grid.npz`` from a finished premap grid.

    Inputs:  path to write, the grid, and the name of the frame it is in.
    Outputs: none. The file holds the log-odds, the grid metadata, a format
             version and a hash of the log-odds. It holds no start pose.
    Errors:  ValueError if frame_id is empty. DataFileError if the file
             cannot be written.
    """
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError('frame_id must be a non-empty string')
    p_hit, p_miss, p_min, p_max = grid.model
    log_odds = np.ascontiguousarray(grid.log_odds, dtype=np.float32)

    # Build the archive in memory, then write it in one atomic step.
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        log_odds=log_odds,
        log_odds_sha256=np.array(array_sha256(log_odds)),
        format_version=np.array(RAW_GRID_FORMAT_VERSION, dtype=np.int64),
        frame_id=np.array(frame_id.strip()),
        resolution_m=np.array(grid.resolution_m, dtype=np.float64),
        half_size_m=np.array(grid.half_size_m, dtype=np.float64),
        origin_x=np.array(grid.origin_xy[0], dtype=np.float64),
        origin_y=np.array(grid.origin_xy[1], dtype=np.float64),
        p_hit=np.array(p_hit, dtype=np.float64),
        p_miss=np.array(p_miss, dtype=np.float64),
        p_min=np.array(p_min, dtype=np.float64),
        p_max=np.array(p_max, dtype=np.float64),
    )
    atomic_write_bytes(path, buffer.getvalue())


def load_raw_grid(path: str | Path) -> RawGrid:
    """
    Read and fully check ``raw_grid.npz``.

    Inputs:  path of an existing raw grid file.
    Outputs: a ``RawGrid``. Call ``.to_grid()`` to get a ``LogOddsGrid``.
    Errors:  DataFileError if the file is missing, is not a valid archive,
             has missing or extra keys, has a different format version, fails
             its hash check, or describes an invalid grid.
    """
    path = Path(path)
    hint_rerun = 're-run premap_builder to write a fresh raw_grid.npz'

    # Step 1: open the archive. pickle is refused, so a file cannot run code.
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
    except FileNotFoundError as exc:
        raise _file_error('the file does not exist', path, exc) from exc
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile,
            pickle.UnpicklingError) as exc:
        raise DataFileError(
            'the file is not a readable raw grid archive',
            hint=hint_rerun, file=path, detail=str(exc)) from exc

    # Step 2: exact key set.
    missing = [k for k in _RAW_KEYS if k not in data]
    extra = sorted(k for k in data if k not in _RAW_KEYS)
    if missing or extra:
        problems = [f'missing key {k!r}' for k in missing]
        problems += [f'unexpected key {k!r}' for k in extra]
        raise DataFileError.from_problems(
            problems, source=path, hint=hint_rerun)

    # Step 3: format version, checked before anything else is trusted.
    version = _scalar(data['format_version'], 'format_version', path)
    if version != RAW_GRID_FORMAT_VERSION:
        raise DataFileError(
            'the raw grid was written by a different version of the code',
            hint=hint_rerun, file=path, found=version,
            expected=RAW_GRID_FORMAT_VERSION)

    # Step 4: array shape and hash.
    log_odds = np.asarray(data['log_odds'])
    if log_odds.ndim != 2 or log_odds.shape[0] != log_odds.shape[1]:
        raise DataFileError(
            'log_odds must be a square 2D array', hint=hint_rerun,
            file=path, shape=log_odds.shape)
    log_odds = log_odds.astype(np.float32, copy=False)
    stored_hash = _scalar(data['log_odds_sha256'], 'log_odds_sha256', path)
    if array_sha256(log_odds) != stored_hash:
        raise DataFileError(
            'the log-odds do not match their stored hash, so the file is '
            'corrupt or was edited',
            hint=hint_rerun, file=path)

    # Step 5: metadata, then prove it describes a valid grid.
    raw = RawGrid(
        log_odds=log_odds,
        frame_id=str(_scalar(data['frame_id'], 'frame_id', path)),
        resolution_m=float(_scalar(data['resolution_m'], 'resolution_m', path)),
        half_size_m=float(_scalar(data['half_size_m'], 'half_size_m', path)),
        origin_xy=(float(_scalar(data['origin_x'], 'origin_x', path)),
                   float(_scalar(data['origin_y'], 'origin_y', path))),
        p_hit=float(_scalar(data['p_hit'], 'p_hit', path)),
        p_miss=float(_scalar(data['p_miss'], 'p_miss', path)),
        p_min=float(_scalar(data['p_min'], 'p_min', path)),
        p_max=float(_scalar(data['p_max'], 'p_max', path)),
    )
    try:
        raw.to_grid()
    except ValueError as exc:
        raise DataFileError(
            'the stored metadata does not describe a valid grid',
            hint=hint_rerun, file=path, detail=str(exc)) from exc
    return raw


# ---------------------------------------------------------------- internals

def _scalar(value: np.ndarray, key: str, path: Path) -> Any:
    """Return the Python value inside a 0-d array, or raise DataFileError."""
    arr = np.asarray(value)
    if arr.ndim != 0:
        raise DataFileError(
            f'{key} must be a single value',
            hint='re-run premap_builder to write a fresh raw_grid.npz',
            file=path, shape=arr.shape)
    return arr.item()


def _file_error(message: str, path: Path, exc: BaseException) -> DataFileError:
    """Build a DataFileError for an OS-level failure on one file."""
    return DataFileError(
        message,
        hint='check that the path exists, is readable and has free disk space',
        file=path, detail=str(exc),
    )
