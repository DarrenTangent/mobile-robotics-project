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
Typed, validated configuration for the mapping package (no ROS imports).

Two YAML files are loaded into frozen dataclasses:

* ``config/arena.yaml``: the court and the competition-day choices.
* ``config/mapping.yaml``: every tuning parameter, grouped in sections.

The dataclasses below are the schema.  Each field is declared once, with its
constraints, and the loader checks the YAML against it:

* every key is required (no hidden defaults, so the YAML is the one source
  of truth);
* unknown keys are rejected, with a "did you mean" suggestion;
* types, ranges and relations between keys are checked;
* all problems are collected and reported together in one ``ConfigError``,
  so a file can be fixed in one pass.

Typical use::

    arena = load_arena_config(path_to_arena_yaml)
    cfg = load_mapping_config(path_to_mapping_yaml)
    check_compatible(arena, cfg)
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import difflib
import functools
import math
import operator
from pathlib import Path
import re
from typing import Any, get_type_hints, Tuple

from mapping_package.errors import ConfigError
import yaml

__all__ = [
    'COLOURS',
    'ArenaConfig',
    'CandidatesConfig',
    'CloudConfig',
    'GridConfig',
    'HeadingConfig',
    'LandmarksConfig',
    'LiveMapConfig',
    'MappingConfig',
    'RobotConfig',
    'RosConfig',
    'VisibilityConfig',
    'WALL_KINDS',
    'WallsConfig',
    'arena_config_from_dict',
    'check_compatible',
    'load_arena_config',
    'load_mapping_config',
    'mapping_config_from_dict',
]

# The colours of the four corner zones (the coloured sheets on the floor).
COLOURS = ('red', 'blue', 'green', 'yellow')

# The kinds of court wall, for arena.yaml first_wall.
WALL_KINDS = ('long', 'short')

_HINT = (
    'every key is required and the code has no hidden defaults; '
    'compare with the shipped file in the package config/ folder')

_MAX_SHOWN_CHARS = 40
_LIMITS = (
    ('gt', operator.gt, '>'),
    ('ge', operator.ge, '>='),
    ('lt', operator.lt, '<'),
    ('le', operator.le, '<='),
)


# ---------------------------------------------------------------- validation

class _Invalid(Exception):
    """One value failed validation; the message says why."""


def _show(value: Any) -> str:
    """Return a short single-line rendering of a value for messages."""
    text = ' '.join(repr(value).split())
    if len(text) > _MAX_SHOWN_CHARS:
        text = text[:_MAX_SHOWN_CHARS - 3] + '...'
    return text


def _f(**constraints: Any) -> Any:
    """
    Declare a required config field.

    Constraints: ``gt``, ``ge``, ``lt``, ``le`` for numbers; ``choices`` and
    ``regex`` (a ``(pattern, description)`` pair) for text; ``parser`` for a
    custom conversion function that raises ``_Invalid``.
    """
    return dataclasses.field(metadata=constraints)


def _check_limits(value: float, constraints: Mapping[str, Any]) -> None:
    for name, compare, symbol in _LIMITS:
        if name in constraints and not compare(value, constraints[name]):
            raise _Invalid(f'must be {symbol} {constraints[name]}, got {_show(value)}')


def _is_finite(value: float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _convert(tp: type, value: Any, constraints: Mapping[str, Any]) -> Any:
    """Check one value against its type and constraints; return the clean value."""
    parser = constraints.get('parser')
    if parser is not None:
        return parser(value)

    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _Invalid(f'must be a number, got {_show(value)}')
        if not _is_finite(value):
            raise _Invalid(f'must be a finite number, got {_show(value)}')
        _check_limits(value, constraints)
        return float(value)

    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _Invalid(f'must be a whole number, got {_show(value)}')
        _check_limits(value, constraints)
        return value

    if tp is str:
        if not isinstance(value, str):
            raise _Invalid(f'must be text, got {_show(value)}')
        choices = constraints.get('choices')
        if choices is not None and value not in choices:
            raise _Invalid(
                'must be one of {}, got {}{}'.format(
                    ', '.join(choices), _show(value), _suggest(value, choices)))
        regex = constraints.get('regex')
        if regex is not None and not re.fullmatch(regex[0], value):
            raise _Invalid(f'must be {regex[1]}, got {_show(value)}')
        return value

    raise TypeError(f'unsupported config field type: {tp!r}')  # a bug in the schema


def _suggest(key: str, known: Any) -> str:
    """Return ' (did you mean ...?)' for the closest known name, or ''."""
    close = difflib.get_close_matches(str(key), [str(k) for k in known], n=1)
    return f" (did you mean '{close[0]}'?)" if close else ''


def _join(where: str, key: Any) -> str:
    return f'{where}.{key}' if where else str(key)


@functools.lru_cache(maxsize=None)
def _hints(cls: type) -> dict[str, Any]:
    """
    Return the resolved field types of a schema dataclass, cached per class.

    The annotations are strings (``from __future__ import annotations``), so
    ``get_type_hints`` evaluates them here.  On Python 3.8 that only works
    for forms 3.8 knows: plain classes and ``typing.Tuple``, not ``X | Y``
    or ``tuple[...]``.  Running the tests on 3.8 catches a bad annotation.
    """
    return get_type_hints(cls)


def _build(cls: type, data: Any, where: str, problems: list[str]) -> Any:
    """
    Build ``cls`` from a mapping, appending every problem found to ``problems``.

    Returns None when the section cannot be built.
    """
    label = where or cls.__name__
    if not isinstance(data, Mapping):
        problems.append(f'{label}: must be a mapping of keys to values, got {_show(data)}')
        return None

    fields = dataclasses.fields(cls)
    names = [f.name for f in fields]
    for key in data:
        if key not in names:
            problems.append(f'{_join(where, key)}: unknown key{_suggest(key, names)}')

    values: dict[str, Any] = {}
    for field in fields:
        path = _join(where, field.name)
        if field.name not in data:
            problems.append(f'{path}: missing')
            continue
        tp = _hints(cls)[field.name]
        if dataclasses.is_dataclass(tp):
            nested = _build(tp, data[field.name], path, problems)
            if nested is not None:
                values[field.name] = nested
            continue
        try:
            values[field.name] = _convert(tp, data[field.name], field.metadata)
        except _Invalid as exc:
            problems.append(f'{path}: {exc}')

    if len(values) != len(fields):
        return None
    obj = cls(**values)
    cross_check = getattr(obj, '_cross_check', None)
    if cross_check is not None:
        problems.extend(f'{label}: {message}' for message in cross_check())
    return obj


def _parse(cls: type, data: Any, source: Any) -> Any:
    problems: list[str] = []
    obj = _build(cls, data, '', problems)
    if problems:
        raise ConfigError.from_problems(problems, source=source, hint=_HINT)
    return obj


def _parse_corner_zones(value: Any) -> Tuple[str, ...]:
    """
    Check the corner zone colours, listed counter-clockwise from the map origin.

    Input:   the YAML list, e.g. ``[red, yellow, blue, green]``.
    Output:  the four colours as a tuple, in file order.
    Errors:  ``_Invalid`` unless it is a list of the four colours in
             ``COLOURS``, each exactly once.
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise _Invalid(f'must be a list of the four zone colours, got {_show(value)}')
    for colour in value:
        if colour not in COLOURS:
            raise _Invalid(
                'unknown colour {}, must be one of {}{}'.format(
                    _show(colour), ', '.join(COLOURS),
                    _suggest(colour, COLOURS) if isinstance(colour, str) else ''))
    if len(value) != len(COLOURS) or len(set(value)) != len(COLOURS):
        raise _Invalid(
            f'must name each of {", ".join(COLOURS)} exactly once, got {_show(value)}')
    return tuple(value)


def _parse_glass_wall(value: Any) -> Tuple[str, ...]:
    """
    Check the glass wall: the two corner zone colours at its ends, or null.

    Input:   the YAML value, e.g. ``[red, yellow]`` or ``null``.
    Output:  the two colours as a tuple, or an empty tuple for no glass wall.
    Errors:  ``_Invalid`` unless it is null or two different colours in
             ``COLOURS`` (that they share a wall is checked with the zones).
    """
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise _Invalid(f'must be null or a list of two zone colours, got {_show(value)}')
    for colour in value:
        if colour not in COLOURS:
            raise _Invalid(f'unknown colour {_show(colour)}, must be one of {", ".join(COLOURS)}')
    if len(value) != 2 or value[0] == value[1]:
        raise _Invalid(f'must name two different zone colours, got {_show(value)}')
    return tuple(value)


# ------------------------------------------------------------------- schema

@dataclasses.dataclass(frozen=True)
class RobotConfig:
    """Size and camera mounting of the car."""

    radius_m: float = _f(gt=0.05, le=1.0)
    clearance_margin_m: float = _f(ge=0.0, le=0.5)
    camera_height_m: float = _f(gt=0.0, le=1.0)
    camera_x_m: float = _f(ge=-1.0, le=1.0)
    camera_y_m: float = _f(ge=-1.0, le=1.0)


@dataclasses.dataclass(frozen=True)
class GridConfig:
    """Occupancy grid size and the log-odds update model."""

    resolution_m: float = _f(ge=0.01, le=0.25)
    half_size_m: float = _f(gt=2.0, le=50.0)
    p_hit: float = _f(gt=0.5, lt=1.0)
    p_miss: float = _f(gt=0.0, lt=0.5)
    p_min: float = _f(gt=0.0, lt=0.5)
    p_max: float = _f(gt=0.5, lt=1.0)
    p_free: float = _f(gt=0.0, lt=0.5)
    p_occupied: float = _f(gt=0.5, lt=1.0)

    def _cross_check(self) -> list[str]:
        problems = []
        if self.p_min >= self.p_free:
            problems.append(f'p_min ({self.p_min}) must be below p_free ({self.p_free})')
        if self.p_occupied >= self.p_max:
            problems.append(f'p_occupied ({self.p_occupied}) must be below p_max ({self.p_max})')
        return problems


@dataclasses.dataclass(frozen=True)
class CloudConfig:
    """Point cloud filtering into obstacle points (no upper height limit)."""

    stride: int = _f(ge=1, le=50)
    min_range_m: float = _f(ge=0.0, le=5.0)
    max_range_m: float = _f(gt=0.5, le=40.0)
    grid_max_range_m: float = _f(gt=0.5, le=40.0)
    obstacle_z_min_m: float = _f(ge=0.0, le=2.0)

    def _cross_check(self) -> list[str]:
        problems = []
        if self.min_range_m >= self.max_range_m:
            problems.append(
                f'min_range_m ({self.min_range_m}) must be below max_range_m ({self.max_range_m})')
        if self.grid_max_range_m > self.max_range_m:
            problems.append(
                f'grid_max_range_m ({self.grid_max_range_m}) must not be above '
                f'max_range_m ({self.max_range_m})')
        if self.grid_max_range_m <= self.min_range_m:
            problems.append(
                f'grid_max_range_m ({self.grid_max_range_m}) must be above '
                f'min_range_m ({self.min_range_m})')
        return problems


@dataclasses.dataclass(frozen=True)
class HeadingConfig:
    """
    Heading correction of each premap frame from the court axes.

    ``search_yaw_deg`` 0 turns it off.
    """

    search_yaw_deg: float = _f(ge=0.0, le=10.0)
    min_points: int = _f(ge=1, le=1_000_000)
    gain: float = _f(gt=0.0, le=1.0)
    min_contrast: float = _f(ge=0.0, le=10.0)
    lock_frames: int = _f(ge=1, le=100)
    relock_frames: int = _f(ge=0, le=10_000)


@dataclasses.dataclass(frozen=True)
class WallsConfig:
    """Wall fitting and the checks on the fitted court."""

    ransac_threshold_m: float = _f(gt=0.0, le=0.5)
    ransac_iterations: int = _f(ge=10, le=100_000)
    min_inliers: int = _f(ge=3, le=1_000_000)
    size_warn_m: float = _f(gt=0.0, le=5.0)
    size_error_m: float = _f(gt=0.0, le=5.0)
    scale_warn: float = _f(gt=0.0, le=0.5)
    scale_error: float = _f(gt=0.0, le=0.5)
    angle_tolerance_deg: float = _f(gt=0.0, le=45.0)
    start_margin_m: float = _f(ge=0.0, le=10.0)

    def _cross_check(self) -> list[str]:
        problems = []
        if self.size_warn_m >= self.size_error_m:
            problems.append(
                f'size_warn_m ({self.size_warn_m}) must be below '
                f'size_error_m ({self.size_error_m})')
        if self.scale_warn >= self.scale_error:
            problems.append(
                f'scale_warn ({self.scale_warn}) must be below '
                f'scale_error ({self.scale_error})')
        return problems


@dataclasses.dataclass(frozen=True)
class LandmarksConfig:
    """Finding the obstacles in the premap."""

    wall_exclusion_band_m: float = _f(ge=0.0, le=1.0)
    min_obstacle_area_m2: float = _f(gt=0.0, le=10.0)
    cone_max_size_m: float = _f(gt=0.0, le=5.0)


@dataclasses.dataclass(frozen=True)
class LiveMapConfig:
    """Updating the prior map from the camera during the run (``live_map.py``)."""

    max_range_m: float = _f(gt=0.3, le=10.0)
    wall_band_m: float = _f(ge=0.0, le=1.0)
    box_search_m: float = _f(ge=0.0, le=2.0)
    box_search_deg: float = _f(ge=0.0, le=45.0)
    box_step_deg: float = _f(gt=0.0, le=45.0)
    box_keep_m: float = _f(ge=0.0, le=1.0)
    box_keep_deg: float = _f(ge=0.0, le=45.0)
    box_min_cells: int = _f(ge=1, le=10000)
    box_switch_cells: int = _f(ge=0, le=10000)
    missing_free_fraction: float = _f(gt=0.0, le=1.0)
    new_min_area_m2: float = _f(gt=0.0, le=10.0)
    new_clearance_m: float = _f(ge=0.0, le=2.0)
    publish_period_s: float = _f(gt=0.0, le=60.0)


@dataclasses.dataclass(frozen=True)
class VisibilityConfig:
    """When an obstacle face counts as seen."""

    yolo_range_m: float = _f(gt=0.0, le=20.0)
    hfov_deg: float = _f(gt=0.0, lt=360.0)
    fov_margin_deg: float = _f(ge=0.0, lt=180.0)
    max_incidence_deg: float = _f(gt=0.0, lt=90.0)

    def _cross_check(self) -> list[str]:
        if self.fov_margin_deg >= self.hfov_deg / 2.0:
            return [
                (
                    f'fov_margin_deg ({self.fov_margin_deg}) must be below half of '
                    f'hfov_deg ({self.hfov_deg / 2.0})'
                )
            ]
        return []


@dataclasses.dataclass(frozen=True)
class CandidatesConfig:
    """Viewpoint candidate generation and the face coverage limit."""

    spacing_m: float = _f(ge=0.02, le=2.0)
    n_headings: int = _f(ge=4, le=360)
    face_length_m: float = _f(ge=0.05, le=2.0)
    wall_face_length_m: float = _f(ge=0.0, le=2.0)
    max_blind_fraction: float = _f(ge=0.0, le=1.0)
    replan_shift_m: float = _f(ge=0.0, le=2.0)


_NAME = (r'\S+', 'text without spaces')
_FRAME = (r'[^\s/]\S*', 'a frame name without spaces or a leading slash')


@dataclasses.dataclass(frozen=True)
class RosConfig:
    """Timing, frame names and topic names for the nodes."""

    update_rate_hz: float = _f(gt=0.0, le=50.0)
    tf_max_age_s: float = _f(gt=0.0, le=10.0)
    status_period_s: float = _f(gt=0.0, le=600.0)
    map_frame: str = _f(regex=_FRAME)
    odom_frame: str = _f(regex=_FRAME)
    premap_frame: str = _f(regex=_FRAME)
    base_frame: str = _f(regex=_FRAME)
    cloud_topic: str = _f(regex=_NAME)

    def _cross_check(self) -> list[str]:
        problems = []
        for other in ('map_frame', 'odom_frame', 'base_frame'):
            if self.premap_frame == getattr(self, other):
                problems.append(
                    f'premap_frame ({self.premap_frame!r}) must differ from {other}')
        return problems


@dataclasses.dataclass(frozen=True)
class MappingConfig:
    """All tuning parameters, as loaded from ``mapping.yaml``."""

    robot: RobotConfig
    grid: GridConfig
    cloud: CloudConfig
    heading: HeadingConfig
    walls: WallsConfig
    landmarks: LandmarksConfig
    live_map: LiveMapConfig
    visibility: VisibilityConfig
    candidates: CandidatesConfig
    ros: RosConfig


@dataclasses.dataclass(frozen=True)
class ArenaConfig:
    """
    The court, its corner zones and the premap start, as loaded from ``arena.yaml``.

    The map frame is fixed to the court: origin at the corner of
    ``corner_zones_ccw[0]``, x along the wall towards the corner of
    ``corner_zones_ccw[1]`` (long or short, as ``first_wall`` says), y along
    the other wall towards the corner of ``corner_zones_ccw[3]``.
    """

    court_length_m: float = _f(gt=1.0, le=100.0)
    court_width_m: float = _f(gt=1.0, le=100.0)
    zone_length_m: float = _f(gt=0.0, le=5.0)
    zone_width_m: float = _f(gt=0.0, le=5.0)
    corner_zones_ccw: Tuple[str, ...] = _f(parser=_parse_corner_zones)
    premap_start_zone: str = _f(choices=COLOURS)
    first_wall: str = _f(choices=WALL_KINDS)
    glass_wall: Tuple[str, ...] = _f(parser=_parse_glass_wall)

    def glass_wall_index(self) -> int | None:
        """Return k of the glass wall (zones[k] to zones[k + 1]), or None if there is none."""
        if not self.glass_wall:
            return None
        zones = self.corner_zones_ccw
        for k in range(4):
            if {zones[k], zones[(k + 1) % 4]} == set(self.glass_wall):
                return k
        return None

    @property
    def zone_diagonal_m(self) -> float:
        """Diagonal of one corner zone, metres: the farthest a point in it is from its corner."""
        return math.hypot(self.zone_length_m, self.zone_width_m)

    def _cross_check(self) -> list[str]:
        problems = []
        if self.court_length_m < self.court_width_m:
            problems.append(
                f'court_length_m ({self.court_length_m}) must not be below court_width_m '
                f'({self.court_width_m}); the length is the long side')
        if self.zone_length_m < self.zone_width_m:
            problems.append(
                f'zone_length_m ({self.zone_length_m}) must not be below zone_width_m '
                f'({self.zone_width_m}); the length is the long side')
        if self.glass_wall and self.glass_wall_index() is None:
            problems.append(
                f'glass_wall {list(self.glass_wall)} must be two neighbouring zones in '
                f'corner_zones_ccw {list(self.corner_zones_ccw)}')
        if self.zone_length_m >= self.court_width_m / 2.0:
            problems.append(
                f'zone_length_m ({self.zone_length_m}) must be below half of '
                f'court_width_m ({self.court_width_m / 2.0})')
        return problems


# ------------------------------------------------------------------ loading

class _UniqueKeyLoader(yaml.SafeLoader):
    """A safe YAML loader that rejects duplicate keys instead of keeping the last."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == 'tag:yaml.org,2002:merge':
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in seen
            except TypeError:  # unhashable key; the parent class reports it
                continue
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    None, None, f'found duplicate key {key!r}', key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _read_yaml(path: str | Path) -> Any:
    """Read a YAML file, turning every failure into a ConfigError."""
    file = Path(path)
    try:
        text = file.read_text(encoding='utf-8-sig')  # also strips a Windows BOM
    except FileNotFoundError:
        raise ConfigError(
            'config file not found', path=str(file),
            hint='check the path; the shipped files are in the package config/ folder') from None
    except UnicodeDecodeError as exc:
        raise ConfigError(
            'config file is not valid UTF-8 text', path=str(file), byte_position=exc.start,
            hint='re-save the file as UTF-8') from None
    except OSError as exc:
        raise ConfigError(
            f'cannot read config file: {exc.strerror or exc}', path=str(file),
            hint='check that the path is a file and that you may read it') from None

    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, 'problem_mark', None)
        where = {'line': mark.line + 1, 'column': mark.column + 1} if mark else {}
        raise ConfigError(
            f"invalid YAML: {getattr(exc, 'problem', None) or exc}", path=str(file), **where,
            hint='check indentation (spaces only, no tabs), colons and quotes near that line',
        ) from None
    if data is None:
        raise ConfigError(
            'config file is empty', path=str(file),
            hint='copy the shipped file from the package config/ folder and edit it')
    return data


def arena_config_from_dict(data: Any, *, source: Any = None) -> ArenaConfig:
    """Validate a dict (e.g. loaded YAML) and return the ArenaConfig, or raise ConfigError."""
    return _parse(ArenaConfig, data, source)


def mapping_config_from_dict(data: Any, *, source: Any = None) -> MappingConfig:
    """Validate a dict (e.g. loaded YAML) and return the MappingConfig, or raise ConfigError."""
    return _parse(MappingConfig, data, source)


def load_arena_config(path: str | Path) -> ArenaConfig:
    """Load and validate ``arena.yaml``.  Raises ConfigError listing every problem."""
    return arena_config_from_dict(_read_yaml(path), source=path)


def load_mapping_config(path: str | Path) -> MappingConfig:
    """Load and validate ``mapping.yaml``.  Raises ConfigError listing every problem."""
    return mapping_config_from_dict(_read_yaml(path), source=path)


def check_compatible(arena: ArenaConfig, config: MappingConfig) -> None:
    """
    Check the two files against each other.  Raises ConfigError on a mismatch.

    The premap grid is centred on the start position, which is in a corner of
    the court, so it must reach at least the court diagonal.
    """
    diagonal = math.hypot(arena.court_length_m, arena.court_width_m)
    if config.grid.half_size_m < diagonal:
        raise ConfigError(
            'the premap grid is too small to hold the court',
            grid_half_size_m=config.grid.half_size_m, court_diagonal_m=round(diagonal, 2),
            hint=f'raise grid.half_size_m in mapping.yaml to at least {math.ceil(diagonal)}')
