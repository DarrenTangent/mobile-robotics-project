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

"""Tests for mapping_package.errors."""

import copy
from pathlib import Path
import pickle

from mapping_package import errors
from mapping_package.errors import (
    ConfigError,
    CoverageError,
    DataFileError,
    LandmarkError,
    MappingError,
    WallFitError,
)
import pytest

ALL_SUBCLASSES = [ConfigError, DataFileError, WallFitError, LandmarkError, CoverageError]


# ---------------------------------------------------------------- layout

def test_full_layout_matches_documented_format():
    err = WallFitError(
        'only 2 walls found (need 3)',
        hint='drive closer to the front wall',
        step='walls', inliers=[412, 388], threshold_m=0.05)
    assert str(err) == (
        'WallFitError: only 2 walls found (need 3)\n'
        '  step: walls | inliers: [412, 388] | threshold_m: 0.05\n'
        '  Hint: drive closer to the front wall')


def test_message_only():
    assert str(ConfigError('bad value')) == 'ConfigError: bad value'


def test_hint_without_context():
    err = DataFileError('missing file', hint='run premap_builder first')
    assert str(err) == 'DataFileError: missing file\n  Hint: run premap_builder first'


def test_context_without_hint():
    err = DataFileError('missing file', path='/tmp/a.npz')
    assert str(err) == 'DataFileError: missing file\n  path: /tmp/a.npz'


def test_empty_error_prints_type_name_only():
    assert str(MappingError()) == 'MappingError'


def test_context_keeps_insertion_order():
    err = ConfigError('x', zebra=1, apple=2, mango=3)
    assert list(err.context) == ['zebra', 'apple', 'mango']
    assert str(err).splitlines()[1] == '  zebra: 1 | apple: 2 | mango: 3'


def test_multiline_hint_is_indented_under_label():
    err = ConfigError('x', hint='first line\nsecond line')
    assert str(err).splitlines()[1:] == ['  Hint: first line', '        second line']


def test_blank_hint_is_ignored():
    assert MappingError('x', hint='  \n ').hint is None
    assert str(MappingError('x', hint='')) == 'MappingError: x'


def test_non_string_message_is_converted():
    assert MappingError(42).message == '42'
    assert MappingError(ValueError('inner')).message == 'inner'


# ------------------------------------------------------- value formatting

def test_long_list_value_is_truncated():
    err = ConfigError('x', values=list(range(10_000)))
    line = str(err).splitlines()[1]
    assert len(line) < 120
    assert '...' in line


def test_long_string_value_is_truncated_to_limit():
    line = str(ConfigError('x', text='a' * 500)).splitlines()[1]
    assert line == '  text: ' + 'a' * 77 + '...'


def test_newlines_in_values_cannot_break_the_layout():
    err = ConfigError('x', text='line one\nline two\ttabbed')
    assert len(str(err).splitlines()) == 2
    assert 'line one line two tabbed' in str(err)


def test_empty_string_value_is_visible():
    assert str(ConfigError('x', key='')).splitlines()[1] == "  key: ''"


def test_none_value_is_shown():
    assert str(ConfigError('x', key=None)).splitlines()[1] == '  key: None'


def test_path_value_is_shown_as_plain_path():
    err = DataFileError('x', path=Path('/data/raw_grid.npz'))
    assert str(err).splitlines()[1] == '  path: /data/raw_grid.npz'


def test_broken_repr_does_not_hide_the_real_error():
    class Broken:
        def __repr__(self):
            raise RuntimeError('repr is broken')

    text = str(ConfigError('real problem', thing=Broken()))
    assert 'real problem' in text
    assert 'Broken' in text


def test_broken_fspath_does_not_hide_the_real_error():
    class BrokenPath:
        def __fspath__(self):
            raise RuntimeError('fspath is broken')

    text = str(ConfigError('real problem', path=BrokenPath()))
    assert 'real problem' in text
    assert '<unprintable BrokenPath>' in text


def test_recursive_structure_does_not_hang():
    loop = []
    loop.append(loop)
    assert 'loop' in str(ConfigError('x', loop=loop))


# ---------------------------------------------------------- hierarchy

@pytest.mark.parametrize('cls', ALL_SUBCLASSES)
def test_subclasses_are_caught_by_base_class(cls):
    with pytest.raises(MappingError):
        raise cls('boom')


@pytest.mark.parametrize('cls', ALL_SUBCLASSES)
def test_subclass_name_appears_in_output(cls):
    assert str(cls('boom')).startswith(cls.__name__ + ': boom')


def test_subclasses_are_distinct_types():
    with pytest.raises(WallFitError):
        try:
            raise WallFitError('walls')
        except ConfigError:  # must not catch a sibling
            pytest.fail('ConfigError caught a WallFitError')


def test_all_public_names_are_exported():
    for name in errors.__all__:
        assert hasattr(errors, name)


# ------------------------------------------------------- add_context

def test_add_context_appends_new_keys_and_returns_self():
    err = WallFitError('x', inliers=3)
    assert err.add_context(step='walls') is err
    assert list(err.context) == ['inliers', 'step']


def test_add_context_does_not_overwrite_existing_keys():
    err = WallFitError('x', step='ransac')
    err.add_context(step='outer', phase='premap')
    assert err.context == {'step': 'ransac', 'phase': 'premap'}


def test_add_context_works_when_re_raised():
    with pytest.raises(WallFitError) as info:
        try:
            raise WallFitError('x')
        except MappingError as exc:
            raise exc.add_context(step='walls')  # noqa: B904 (same object re-raised)
    assert info.value.context['step'] == 'walls'


# ---------------------------------------------------------- from_problems

def test_from_problems_lists_every_problem():
    err = ConfigError.from_problems(
        ['a is missing', 'b must be > 0'], source='mapping.yaml', hint='edit the file')
    assert isinstance(err, ConfigError)
    assert str(err) == (
        'ConfigError: 2 problems found in mapping.yaml:\n'
        '  - a is missing\n'
        '  - b must be > 0\n'
        '  Hint: edit the file')


def test_from_problems_singular_and_no_source():
    err = ConfigError.from_problems(['only one'])
    assert err.message.startswith('1 problem found:')


def test_from_problems_ignores_blank_entries():
    err = ConfigError.from_problems(['', '  ', 'real'])
    assert err.message.startswith('1 problem found:')


def test_from_problems_accepts_a_generator():
    err = ConfigError.from_problems(str(i) for i in range(3))
    assert err.message.startswith('3 problems found:')


@pytest.mark.parametrize('empty', [[], ['', ' '], iter([])])
def test_from_problems_rejects_no_problems(empty):
    with pytest.raises(ValueError):
        ConfigError.from_problems(empty)


def test_from_problems_passes_context_through():
    err = ConfigError.from_problems(['p'], section='grid')
    assert err.context == {'section': 'grid'}


# -------------------------------------------------- logging and reports

def test_signature_is_equal_for_repeats_and_differs_otherwise():
    a = WallFitError('no walls', step='walls')
    b = WallFitError('no walls', step='other')
    assert a.signature == b.signature
    assert a.signature != WallFitError('different').signature
    assert a.signature != ConfigError('no walls').signature


def test_short_is_a_single_line():
    err = ConfigError('first line\nsecond line', hint='h', key='k')
    assert err.short() == 'ConfigError: first line second line [key=k]'
    assert '\n' not in err.short()


def test_short_without_context_or_message():
    assert ConfigError('x').short() == 'ConfigError: x'
    assert ConfigError().short() == 'ConfigError'


def test_to_dict_is_yaml_safe():
    yaml = pytest.importorskip('yaml')
    err = WallFitError('x', hint='h', n=3, ratio=0.5, ok=True, none=None,
                       path=Path('/a/b'), items=[1, 2, 3])
    data = err.to_dict()
    assert data['type'] == 'WallFitError'
    assert data['message'] == 'x'
    assert data['hint'] == 'h'
    assert data['context']['path'] == '/a/b'
    assert data['context']['items'] == '[1, 2, 3]'
    assert yaml.safe_load(yaml.safe_dump(data)) == data


# ----------------------------------------------- copying and pickling

@pytest.mark.parametrize('clone', [
    lambda e: pickle.loads(pickle.dumps(e)),
    copy.copy,
    copy.deepcopy,
])
def test_error_survives_pickle_and_copy(clone):
    err = WallFitError('walls', hint='h', step='walls', inliers=[1, 2])
    other = clone(err)
    assert type(other) is WallFitError
    assert str(other) == str(err)
    assert other.hint == 'h'
    assert other.context == {'step': 'walls', 'inliers': [1, 2]}


def test_repr_shows_message_hint_and_context():
    err = ConfigError('bad', hint='fix', key='k')
    assert repr(err) == "ConfigError('bad', hint='fix', key=k)"


def test_context_key_named_message_is_allowed():
    err = ConfigError('real message', message='a context value')
    assert err.message == 'real message'
    assert err.context == {'message': 'a context value'}


def test_long_source_path_keeps_its_file_name():
    from pathlib import Path
    folder = '/home/user/' + 'very_long_directory_name/' * 8
    for source in (folder + 'arena.yaml', Path(folder) / 'arena.yaml'):
        err = MappingError.from_problems(['a'], source=source, hint='h')
        first = str(err).splitlines()[0]
        assert first.endswith('arena.yaml:')
        assert len(first) < 200


def test_long_path_context_value_keeps_its_file_name():
    from pathlib import Path
    folder = '/home/user/' + 'very_long_directory_name/' * 8
    err = MappingError('bad', file=Path(folder) / 'arena.yaml')
    assert 'arena.yaml' in str(err)
    assert 'arena.yaml' in err.short()
