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

"""Tests for mapping_package.config."""

import copy
import dataclasses
import math
from pathlib import Path

from mapping_package.config import (
    arena_config_from_dict,
    ArenaConfig,
    check_compatible,
    COLOURS,
    load_arena_config,
    load_mapping_config,
    mapping_config_from_dict,
    MappingConfig,
)
from mapping_package.errors import ConfigError
import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config'
ARENA_YAML = CONFIG_DIR / 'arena.yaml'
MAPPING_YAML = CONFIG_DIR / 'mapping.yaml'


# ----------------------------------------------------------------- helpers

@pytest.fixture
def arena_data():
    return yaml.safe_load(ARENA_YAML.read_text())


@pytest.fixture
def mapping_data():
    return yaml.safe_load(MAPPING_YAML.read_text())


def set_path(data, dotted, value):
    """Return a deep copy of data with the key at ``a.b.c`` set to value."""
    data = copy.deepcopy(data)
    *parents, last = dotted.split('.')
    node = data
    for key in parents:
        node = node[key]
    node[last] = value
    return data


def del_path(data, dotted):
    data = copy.deepcopy(data)
    *parents, last = dotted.split('.')
    node = data
    for key in parents:
        node = node[key]
    del node[last]
    return data


def problems_of(call, *args):
    """Run a loader that must fail and return the ConfigError."""
    with pytest.raises(ConfigError) as info:
        call(*args)
    return info.value


# ------------------------------------------------------------ shipped files

def test_shipped_arena_file_loads():
    arena = load_arena_config(ARENA_YAML)
    assert isinstance(arena, ArenaConfig)
    assert arena.corner_zones_ccw == ('red', 'yellow', 'blue', 'green')
    assert arena.premap_start_zone in arena.corner_zones_ccw
    assert arena.first_wall == 'short'
    assert arena.zone_diagonal_m == pytest.approx(math.hypot(1.07, 0.76))


def test_shipped_mapping_file_loads():
    config = load_mapping_config(MAPPING_YAML)
    assert isinstance(config, MappingConfig)
    assert config.grid.resolution_m == 0.05
    assert config.ros.cloud_topic.startswith('/')


def test_shipped_files_are_compatible_with_each_other():
    check_compatible(load_arena_config(ARENA_YAML), load_mapping_config(MAPPING_YAML))


def test_shipped_values_have_the_right_types():
    config = load_mapping_config(MAPPING_YAML)
    assert type(config.grid.half_size_m) is float
    assert type(config.cloud.stride) is int
    assert type(config.ros.map_frame) is str
    assert type(config.walls.angle_tolerance_deg) is float
    assert isinstance(load_arena_config(ARENA_YAML).corner_zones_ccw, tuple)


def test_configs_are_hashable():
    # Frozen configs are hashed when cached or put in sets; a dict field would break this.
    assert hash(load_mapping_config(MAPPING_YAML)) == hash(load_mapping_config(MAPPING_YAML))


def test_configs_are_frozen():
    config = load_mapping_config(MAPPING_YAML)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.grid = None
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.grid.resolution_m = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        load_arena_config(ARENA_YAML).premap_start_zone = 'blue'


def test_loading_accepts_str_and_path():
    assert load_arena_config(str(ARENA_YAML)) == load_arena_config(ARENA_YAML)


def test_loading_the_same_file_twice_gives_equal_configs():
    assert load_mapping_config(MAPPING_YAML) == load_mapping_config(MAPPING_YAML)


def test_from_dict_does_not_change_its_input(mapping_data):
    before = copy.deepcopy(mapping_data)
    mapping_config_from_dict(mapping_data)
    assert mapping_data == before


# ------------------------------------------------------- value validation

@pytest.mark.parametrize('dotted, value, expected', [
    # numbers: wrong kind
    ('grid.resolution_m', 'abc', 'must be a number'),
    ('grid.resolution_m', None, 'must be a number'),
    ('grid.resolution_m', True, 'must be a number'),
    ('grid.resolution_m', [0.05], 'must be a number'),
    ('grid.resolution_m', {'a': 1}, 'must be a number'),
    # numbers: not finite
    ('grid.resolution_m', float('nan'), 'finite'),
    ('grid.resolution_m', float('inf'), 'finite'),
    ('grid.resolution_m', 10 ** 400, 'finite'),
    # numbers: out of range
    ('grid.resolution_m', 0.0, '>= 0.01'),
    ('grid.resolution_m', -0.05, '>= 0.01'),
    ('grid.resolution_m', 5.0, '<= 0.25'),
    ('grid.p_hit', 0.5, '> 0.5'),
    ('grid.p_hit', 1.0, '< 1.0'),
    ('grid.p_miss', 0.5, '< 0.5'),
    ('visibility.max_incidence_deg', 90.0, '< 90.0'),
    ('candidates.max_blind_fraction', 1.5, '<= 1.0'),
    ('robot.camera_x_m', 5.0, '<= 1.0'),
    # integers
    ('cloud.stride', 2.5, 'whole number'),
    ('cloud.stride', 2.0, 'whole number'),
    ('cloud.stride', '4', 'whole number'),
    ('cloud.stride', True, 'whole number'),
    ('cloud.stride', 0, '>= 1'),
    ('walls.ransac_iterations', 5, '>= 10'),
    ('candidates.n_headings', 2, '>= 4'),
    ('heading.min_points', 0, '>= 1'),
    ('heading.gain', 0.0, '> 0.0'),
    ('heading.search_yaw_deg', 20.0, '<= 10.0'),
    ('heading.lock_frames', 0, '>= 1'),
    ('heading.relock_frames', -1, '>= 0'),
    ('walls.scale_error', 0.0, '> 0.0'),
    # text
    ('ros.map_frame', 5, 'must be text'),
    ('ros.map_frame', '', 'frame name'),
    ('ros.map_frame', 'base link', 'frame name'),
    ('ros.map_frame', '/map', 'frame name'),
    ('ros.premap_frame', 'pre map', 'frame name'),
    ('ros.cloud_topic', '', 'without spaces'),
    ('ros.cloud_topic', '/a b', 'without spaces'),
])
def test_bad_mapping_value_is_reported_with_its_full_key(mapping_data, dotted, value, expected):
    err = problems_of(mapping_config_from_dict, set_path(mapping_data, dotted, value))
    assert dotted in err.message
    assert expected in err.message


@pytest.mark.parametrize('dotted, value, expected', [
    ('court_length_m', 'ten', 'must be a number'),
    ('court_length_m', 0.5, '> 1.0'),
    ('court_width_m', -7.0, '> 1.0'),
    ('zone_length_m', 0, '> 0.0'),
    ('zone_width_m', 'wide', 'must be a number'),
    ('premap_start_zone', 'purple', 'must be one of red, blue, green, yellow'),
    ('premap_start_zone', True, 'must be text'),
    ('premap_start_zone', None, 'must be text'),
    ('first_wall', 'medium', 'must be one of long, short'),
    ('first_wall', 3, 'must be text'),
])
def test_bad_arena_value_is_reported(arena_data, dotted, value, expected):
    err = problems_of(arena_config_from_dict, set_path(arena_data, dotted, value))
    assert dotted in err.message
    assert expected in err.message


def test_ints_are_accepted_for_float_fields_and_stored_as_float(mapping_data):
    config = mapping_config_from_dict(set_path(mapping_data, 'grid.half_size_m', 14))
    assert config.grid.half_size_m == 14.0
    assert type(config.grid.half_size_m) is float


def test_text_choice_suggests_the_closest_match(arena_data):
    err = problems_of(arena_config_from_dict, set_path(arena_data, 'premap_start_zone', 'redd'))
    assert "did you mean 'red'" in err.message


@pytest.mark.parametrize('old_key', [
    'obstacle_z_max_m', 'sheet_z_max_m', 'sheet_max_range_m', 'sheet_hsv'])
def test_removed_cloud_keys_are_rejected(mapping_data, old_key):
    # An old mapping.yaml must fail loudly, not keep a setting that does nothing.
    err = problems_of(mapping_config_from_dict, set_path(mapping_data, f'cloud.{old_key}', 1))
    assert f'cloud.{old_key}: unknown key' in err.message


# --------------------------------------------------- missing and unknown keys

def test_missing_key_is_reported(mapping_data):
    err = problems_of(mapping_config_from_dict, del_path(mapping_data, 'grid.resolution_m'))
    assert 'grid.resolution_m: missing' in err.message


def test_missing_section_is_reported(mapping_data):
    data = copy.deepcopy(mapping_data)
    del data['walls']
    assert 'walls: missing' in problems_of(mapping_config_from_dict, data).message


def test_unknown_key_is_rejected_with_a_suggestion(mapping_data):
    data = del_path(mapping_data, 'grid.resolution_m')
    data['grid']['resoluton_m'] = 0.05
    err = problems_of(mapping_config_from_dict, data)
    assert "grid.resoluton_m: unknown key (did you mean 'resolution_m'?)" in err.message


def test_unknown_key_without_a_close_match_has_no_suggestion(mapping_data):
    err = problems_of(mapping_config_from_dict, set_path(mapping_data, 'grid.zzzzzzzz', 1))
    assert 'grid.zzzzzzzz: unknown key' in err.message
    assert 'did you mean' not in err.message


def test_unknown_section_is_rejected(mapping_data):
    err = problems_of(mapping_config_from_dict, set_path(mapping_data, 'extras', {'a': 1}))
    assert 'extras: unknown key' in err.message


def test_unknown_arena_key_is_rejected(arena_data):
    err = problems_of(arena_config_from_dict, set_path(arena_data, 'premap_start_zones', 'red'))
    assert "premap_start_zones: unknown key (did you mean 'premap_start_zone'?)" in err.message


def test_non_string_key_does_not_crash_the_loader(mapping_data):
    data = copy.deepcopy(mapping_data)
    data['grid'][5] = 1
    assert 'grid.5: unknown key' in problems_of(mapping_config_from_dict, data).message


@pytest.mark.parametrize('section', ['grid', 'robot', 'ros', 'walls'])
@pytest.mark.parametrize('bad', [5, 'text', None, [1, 2]])
def test_section_that_is_not_a_mapping_is_reported(mapping_data, section, bad):
    err = problems_of(mapping_config_from_dict, set_path(mapping_data, section, bad))
    assert f'{section}: must be a mapping' in err.message


@pytest.mark.parametrize('bad', [None, 5, 'text', [1, 2]])
def test_top_level_that_is_not_a_mapping_is_reported(bad):
    err = problems_of(mapping_config_from_dict, bad)
    assert 'MappingConfig: must be a mapping' in err.message


# ----------------------------------------------------- reporting all at once

def test_all_problems_are_reported_together(mapping_data):
    data = set_path(mapping_data, 'grid.resolution_m', -1)
    data = set_path(data, 'cloud.stride', 'x')
    data = del_path(data, 'ros.map_frame')
    data = set_path(data, 'walls.typo_key', 1)
    err = problems_of(mapping_config_from_dict, data)
    assert err.message.startswith('4 problems found')
    for text in ('grid.resolution_m', 'cloud.stride', 'ros.map_frame: missing', 'walls.typo_key'):
        assert text in err.message


def test_error_names_the_file_and_has_a_hint():
    err = problems_of(load_mapping_config, ARENA_YAML)  # wrong file on purpose
    assert 'arena.yaml' in str(err)
    assert err.hint and 'required' in err.hint


# ------------------------------------------------------------ cross checks

@pytest.mark.parametrize('dotted, value, expected', [
    ('grid.p_min', 0.4, 'p_min (0.4) must be below p_free'),
    ('grid.p_occupied', 0.99, 'p_occupied (0.99) must be below p_max'),
    ('walls.size_warn_m', 0.2, 'size_warn_m (0.2) must be below size_error_m'),
    ('walls.scale_warn', 0.1, 'scale_warn (0.1) must be below scale_error'),
    ('visibility.fov_margin_deg', 60.0, 'fov_margin_deg (60.0) must be below half of hfov_deg'),
    ('ros.premap_frame', 'odom', "premap_frame ('odom') must differ from odom_frame"),
    ('cloud.grid_max_range_m', 9.0, 'grid_max_range_m (9.0) must not be above max_range_m'),
    ('ros.premap_frame', 'map', "premap_frame ('map') must differ from map_frame"),
])
def test_mapping_cross_checks(mapping_data, dotted, value, expected):
    err = problems_of(mapping_config_from_dict, set_path(mapping_data, dotted, value))
    assert expected in err.message


def test_grid_max_range_must_be_above_min_range(mapping_data):
    data = set_path(mapping_data, 'cloud.min_range_m', 1.0)
    data = set_path(data, 'cloud.grid_max_range_m', 0.8)
    err = problems_of(mapping_config_from_dict, data)
    assert 'grid_max_range_m (0.8) must be above min_range_m (1.0)' in err.message


def test_min_range_must_be_below_max_range(mapping_data):
    data = set_path(set_path(mapping_data, 'cloud.min_range_m', 4.0), 'cloud.max_range_m', 3.0)
    err = problems_of(mapping_config_from_dict, data)
    assert 'min_range_m (4.0) must be below max_range_m (3.0)' in err.message


def test_cross_check_names_its_section(mapping_data):
    err = problems_of(mapping_config_from_dict, set_path(mapping_data, 'grid.p_min', 0.4))
    assert 'grid: p_min' in err.message


def test_cross_check_is_skipped_when_a_value_is_invalid(mapping_data):
    data = set_path(mapping_data, 'grid.p_min', 'bad')
    err = problems_of(mapping_config_from_dict, data)
    assert err.message.startswith('1 problem found')


def test_arena_length_must_not_be_below_width(arena_data):
    data = set_path(set_path(arena_data, 'court_length_m', 7.0), 'court_width_m', 10.0)
    assert 'the length is the long side' in problems_of(arena_config_from_dict, data).message


def test_arena_zone_must_fit(arena_data):
    data = set_path(arena_data, 'zone_length_m', 4.0)
    assert 'zone_length_m (4.0) must be below half' in problems_of(
        arena_config_from_dict, data).message


def test_arena_zone_length_must_not_be_below_width(arena_data):
    data = set_path(set_path(arena_data, 'zone_length_m', 0.7), 'zone_width_m', 0.9)
    assert 'zone_length_m (0.7) must not be below zone_width_m' in problems_of(
        arena_config_from_dict, data).message


@pytest.mark.parametrize('value, expected', [
    ('red', 'must be a list of the four zone colours'),
    (None, 'must be a list of the four zone colours'),
    ({'red': 1}, 'must be a list of the four zone colours'),
    (['red', 'yellow', 'blue'], 'exactly once'),
    (['red', 'yellow', 'blue', 'green', 'red'], 'exactly once'),
    (['red', 'red', 'blue', 'green'], 'exactly once'),
    (['red', 'yellow', 'blue', 'purple'], "unknown colour 'purple'"),
    (['red', 'yelow', 'blue', 'green'], "did you mean 'yellow'"),
    (['red', 'yellow', 'blue', 3], 'unknown colour 3'),
])
def test_bad_corner_zones_are_reported(arena_data, value, expected):
    err = problems_of(arena_config_from_dict, set_path(arena_data, 'corner_zones_ccw', value))
    assert 'corner_zones_ccw' in err.message
    assert expected in err.message


@pytest.mark.parametrize('order', [
    ['red', 'yellow', 'blue', 'green'], ['blue', 'green', 'red', 'yellow'],
    ['green', 'blue', 'yellow', 'red']])
def test_any_order_of_the_four_colours_is_accepted(arena_data, order):
    assert arena_config_from_dict(
        set_path(arena_data, 'corner_zones_ccw', order)).corner_zones_ccw == tuple(order)


@pytest.mark.parametrize('start', COLOURS)
def test_every_colour_is_a_valid_premap_start(arena_data, start):
    data = set_path(arena_data, 'premap_start_zone', start)
    assert arena_config_from_dict(data).premap_start_zone == start


@pytest.mark.parametrize('old_key', ['sheet_size_m', 'start_zone', 'heading_towards'])
def test_removed_arena_keys_are_rejected(arena_data, old_key):
    err = problems_of(arena_config_from_dict, set_path(arena_data, old_key, 'red'))
    assert f'{old_key}: unknown key' in err.message


@pytest.mark.parametrize('dotted', [
    'sheets', 'landmarks.sheet_min_points', 'landmarks.sheet_min_area_frac',
    'landmarks.sheet_max_area_frac', 'landmarks.heading_correction_warn_deg'])
def test_removed_mapping_keys_are_rejected(mapping_data, dotted):
    err = problems_of(mapping_config_from_dict, set_path(mapping_data, dotted, 1))
    assert f'{dotted}: unknown key' in err.message


def test_check_compatible_rejects_a_grid_smaller_than_the_court_diagonal(mapping_data):
    arena = load_arena_config(ARENA_YAML)
    config = mapping_config_from_dict(set_path(mapping_data, 'grid.half_size_m', 5.0))
    err = problems_of(check_compatible, arena, config)
    assert 'too small' in err.message
    assert err.context['court_diagonal_m'] == round(
        math.hypot(arena.court_length_m, arena.court_width_m), 2)
    assert 'at least' in err.hint


def test_check_compatible_accepts_a_grid_exactly_at_the_diagonal(mapping_data):
    arena = load_arena_config(ARENA_YAML)
    diagonal = math.hypot(arena.court_length_m, arena.court_width_m)
    config = mapping_config_from_dict(set_path(mapping_data, 'grid.half_size_m', diagonal))
    check_compatible(arena, config)


# ------------------------------------------------------------ file errors

def write(tmp_path, text, name='config.yaml'):
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


def test_missing_file(tmp_path):
    err = problems_of(load_arena_config, tmp_path / 'nope.yaml')
    assert 'not found' in err.message
    assert 'nope.yaml' in err.context['path']
    assert err.hint


def test_directory_instead_of_file(tmp_path):
    err = problems_of(load_arena_config, tmp_path)
    assert 'cannot read' in err.message


def test_empty_file(tmp_path):
    assert 'empty' in problems_of(load_arena_config, write(tmp_path, '')).message
    assert 'empty' in problems_of(load_arena_config, write(tmp_path, '# only a comment\n')).message


def test_top_level_list(tmp_path):
    err = problems_of(load_arena_config, write(tmp_path, '- a\n- b\n'))
    assert 'ArenaConfig: must be a mapping' in err.message


def test_invalid_yaml_reports_line_and_column(tmp_path):
    err = problems_of(load_arena_config, write(tmp_path, 'a: 1\nb: [1, 2\nc: 3\n'))
    assert 'invalid YAML' in err.message
    assert err.context['line'] >= 2
    assert 'column' in err.context


def test_tab_indentation_is_reported_as_yaml_error(tmp_path):
    err = problems_of(load_mapping_config, write(tmp_path, 'grid:\n\tresolution_m: 0.05\n'))
    assert 'invalid YAML' in err.message
    assert 'tabs' in err.hint


def test_duplicate_key_is_rejected_not_silently_overridden(tmp_path):
    text = ARENA_YAML.read_text() + 'premap_start_zone: blue\n'
    err = problems_of(load_arena_config, write(tmp_path, text))
    assert 'duplicate key' in err.message
    assert 'premap_start_zone' in err.message


def test_duplicate_key_inside_a_section_is_rejected(tmp_path):
    text = MAPPING_YAML.read_text().replace(
        '  half_size_m: 14.0', '  half_size_m: 14.0\n  half_size_m: 20.0', 1)
    assert 'duplicate key' in problems_of(load_mapping_config, write(tmp_path, text)).message


def test_not_utf8_file(tmp_path):
    path = tmp_path / 'bad.yaml'
    path.write_bytes(b'court_length_m: \xff\xfe\x00 10\n')
    err = problems_of(load_arena_config, path)
    assert 'UTF-8' in err.message
    assert 'byte_position' in err.context


def test_utf8_bom_is_accepted(tmp_path):
    path = tmp_path / 'bom.yaml'
    path.write_bytes(b'\xef\xbb\xbf' + ARENA_YAML.read_bytes())
    assert load_arena_config(path) == load_arena_config(ARENA_YAML)


def test_windows_line_endings_are_accepted(tmp_path):
    text = ARENA_YAML.read_text().replace('\n', '\r\n')
    path = tmp_path / 'crlf.yaml'
    path.write_bytes(text.encode())
    assert load_arena_config(path) == load_arena_config(ARENA_YAML)


@pytest.mark.parametrize('literal', ['.nan', '.inf', '-.inf'])
def test_yaml_nan_and_inf_are_rejected(tmp_path, literal):
    text = ARENA_YAML.read_text().replace('court_width_m: 6.38', f'court_width_m: {literal}')
    err = problems_of(load_arena_config, write(tmp_path, text))
    assert 'court_width_m' in err.message and 'finite' in err.message


def test_yaml_yes_and_no_are_not_mistaken_for_text(tmp_path):
    text = ARENA_YAML.read_text().replace('premap_start_zone: red', 'premap_start_zone: yes')
    err = problems_of(load_arena_config, write(tmp_path, text))
    assert 'premap_start_zone: must be text' in err.message


def test_yaml_anchor_and_merge_keys_still_work(tmp_path):
    text = (
        'base: &base {court_length_m: 10.2, court_width_m: 6.25, zone_length_m: 1.07}\n'
        'extra: 1\n')
    # merge keys are allowed by the loader; the schema then rejects the unknown keys
    err = problems_of(load_arena_config, write(tmp_path, text))
    assert 'base: unknown key' in err.message
    assert 'premap_start_zone: missing' in err.message


def test_yaml_loader_cannot_run_python(tmp_path):
    text = 'court_length_m: !!python/object/apply:os.getcwd []\n'
    err = problems_of(load_arena_config, write(tmp_path, text))
    assert 'invalid YAML' in err.message


def test_file_error_is_a_config_error_that_prints_with_hint(tmp_path):
    text = str(problems_of(load_arena_config, tmp_path / 'nope.yaml'))
    assert text.startswith('ConfigError: config file not found')
    assert 'Hint:' in text
