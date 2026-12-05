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
Exception types shared by every module in the mapping package.

Every error the package raises on purpose derives from ``MappingError``, so
callers can catch the whole family with one ``except MappingError``.  Each
error carries three things, and always prints them in the same layout::

    WallFitError: only 2 walls found (need 3)
      step: walls | inliers: [412, 388] | threshold_m: 0.05
      Hint: drive closer to the front wall, or raise wall_ransac_threshold_m

* ``message``: what went wrong, in one sentence.
* ``context``: the facts needed to diagnose it (file, key, step, values).
* ``hint``: what the operator should try next.

This module has no ROS or numpy imports, so it is cheap to import anywhere.
"""

from __future__ import annotations

from collections.abc import Iterable
import os
import reprlib
from typing import Any

__all__ = [
    'ConfigError',
    'CoverageError',
    'DataFileError',
    'LandmarkError',
    'MappingError',
    'WallFitError',
]

# Longest rendering of a single context value.  Keeps one huge array or list
# from flooding a log line.
_MAX_VALUE_CHARS = 80

# Longest rendering of a file path.  Paths are clipped at the start, not the
# end, so the file name is never lost.
_MAX_PATH_CHARS = 120

# Indent for the context and hint lines, and for wrapped hint lines.
_INDENT = '  '
_HINT_LABEL = 'Hint: '

_repr = reprlib.Repr()
_repr.maxlevel = 2
_repr.maxlist = 6
_repr.maxtuple = 6
_repr.maxdict = 6
_repr.maxset = 6
_repr.maxstring = 60
_repr.maxother = 60


def _format_path(value: Any) -> str:
    """Render a path as one line, clipping the start so the file name stays."""
    try:
        text = os.fspath(value) if isinstance(value, os.PathLike) else str(value)
        if not isinstance(text, str):  # bytes path
            text = repr(text)
    except Exception:   # noqa: BLE001
        return f'<unprintable {type(value).__name__}>'
    text = ' '.join(text.split())
    if not text:
        return "''"
    if len(text) > _MAX_PATH_CHARS:
        text = '...' + text[-(_MAX_PATH_CHARS - 3):]
    return text


def _format_value(value: Any) -> str:
    """Render any value as a short, single-line string.  Never raises."""
    try:
        if isinstance(value, str):
            text = value
        elif isinstance(value, os.PathLike):
            return _format_path(value)
            if not isinstance(text, str):  # bytes path
                text = repr(text)
        else:
            text = _repr.repr(value)
    except Exception:   # noqa: BLE001
        return f'<unprintable {type(value).__name__}>'

    text = ' '.join(text.split())  # one line, no runs of whitespace
    if not text:
        return "''"
    if len(text) > _MAX_VALUE_CHARS:
        text = text[:_MAX_VALUE_CHARS - 3] + '...'
    return text


def _plain(value: Any) -> Any:
    """Return value if it is safe to write to YAML, else its short string."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return _format_value(value)


class MappingError(Exception):
    """
    Base class for every deliberate error in the mapping package.

    ``MappingError('message', hint='what to try', key=value, ...)``

    The message is positional-only, so a context key can have any name
    except ``hint``.  Context values are kept as given (no copying), and are
    only turned into text when the error is printed.
    """

    def __init__(
        self,
        message: object = '',
        /,
        *,
        hint: str | None = None,
        **context: Any,
    ) -> None:
        text = str(message).strip()
        super().__init__(text)
        self.message: str = text
        clean_hint = None if hint is None else str(hint).strip()
        self.hint: str | None = clean_hint or None
        self.context: dict[str, Any] = context

    @classmethod
    def from_problems(
        cls,
        problems: Iterable[object],
        /,
        *,
        source: object | None = None,
        hint: str | None = None,
        **context: Any,
    ) -> MappingError:
        """
        Build one error that lists every problem found, not just the first.

        Used by loaders that check many fields, so the operator can fix them
        all in one pass.  ``source`` is usually the file being checked.
        Raises ``ValueError`` if ``problems`` is empty, because raising an
        error with nothing wrong is always a bug in the caller.
        """
        items = [str(p).strip() for p in problems]
        items = [p for p in items if p]
        if not items:
            raise ValueError('from_problems() needs at least one problem')
        count = len(items)
        head = '{} problem{} found'.format(count, '' if count == 1 else 's')
        if source is not None:
            head += f' in {_format_path(source)}'
        message = head + ':\n' + '\n'.join(f'{_INDENT}- {p}' for p in items)
        return cls(message, hint=hint, **context)

    def add_context(self, **more: Any) -> MappingError:
        """
        Add context as the error travels up; returns self for ``raise``.

        Keys that are already set are kept, so the code closest to the fault
        wins and an outer layer cannot overwrite the details.

        Example::

            except MappingError as exc:
                raise exc.add_context(step='walls')
        """
        for key, value in more.items():
            self.context.setdefault(key, value)
        return self

    @property
    def signature(self) -> tuple[str, str]:
        """Return (type name, message), for de-duplicating repeated log lines."""
        return (type(self).__name__, self.message)

    def short(self) -> str:
        """Return a single-line summary for throttled status logs."""
        text = ' '.join(self.message.split())
        line = type(self).__name__ + (': ' + text if text else '')
        if self.context:
            pairs = ', '.join(
                f'{k}={_format_value(v)}' for k, v in self.context.items())
            line += ' [' + pairs + ']'
        return line

    def to_dict(self) -> dict[str, Any]:
        """Return a YAML-safe dict, for writing into report files."""
        return {
            'type': type(self).__name__,
            'message': self.message,
            'hint': self.hint,
            'context': {str(k): _plain(v) for k, v in self.context.items()},
        }

    def __str__(self) -> str:
        name = type(self).__name__
        lines = [name + (': ' + self.message if self.message else '')]
        if self.context:
            lines.append(_INDENT + ' | '.join(
                f'{k}: {_format_value(v)}' for k, v in self.context.items()))
        if self.hint:
            first, *rest = self.hint.splitlines()
            lines.append(_INDENT + _HINT_LABEL + first)
            pad = _INDENT + ' ' * len(_HINT_LABEL)
            lines.extend(pad + line.strip() for line in rest)
        return '\n'.join(lines)

    def __repr__(self) -> str:
        parts = [repr(self.message)]
        if self.hint is not None:
            parts.append(f'hint={self.hint!r}')
        parts.extend(f'{k}={_format_value(v)}' for k, v in self.context.items())
        return '{}({})'.format(type(self).__name__, ', '.join(parts))


class ConfigError(MappingError):
    """A configuration file has a missing, mistyped or out-of-range value."""


class DataFileError(MappingError):
    """
    A data file is missing, unreadable, corrupt, or from a different run.

    Covers ``raw_grid.npz``, ``prior_map.*``, ``landmarks.yaml`` and
    ``viewpoints.yaml``, including hash or version mismatches between them.
    """


class WallFitError(MappingError):
    """The court walls were not found, or were found in the wrong place."""


class LandmarkError(MappingError):
    """A coloured corner sheet is missing or ambiguous, or the frame is wrong."""


class CoverageError(MappingError):
    """No usable viewpoint candidates, or too many faces that nothing can see."""
