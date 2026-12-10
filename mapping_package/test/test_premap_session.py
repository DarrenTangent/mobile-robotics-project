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

"""Tests for mapping_package.premap_session (the mapping/premap_* contract)."""

from mapping_package.premap_session import CLOUD_TIMEOUT_S, PremapSession
import pytest

TOPIC = '/zed/zed_node/point_cloud/cloud_registered'


def _recording(now=10.0):
    session = PremapSession(TOPIC)
    session.cloud_seen(now)
    assert session.start(now)[0]
    return session


def _never_called():
    raise AssertionError('save must not be called')


def test_new_session_is_idle():
    assert not PremapSession(TOPIC).recording


def test_start_without_any_cloud_is_refused():
    ok, message = PremapSession(TOPIC).start(5.0)
    assert not ok
    assert 'no point cloud' in message and TOPIC in message


def test_start_with_a_stale_cloud_is_refused():
    session = PremapSession(TOPIC)
    session.cloud_seen(1.0)
    ok, message = session.start(1.0 + CLOUD_TIMEOUT_S + 0.5)
    assert not ok
    assert 'no point cloud' in message
    assert not session.recording


def test_start_with_a_recent_cloud_records():
    session = PremapSession(TOPIC)
    session.cloud_seen(1.0)
    ok, message = session.start(1.0 + CLOUD_TIMEOUT_S)
    assert ok and session.recording
    assert TOPIC in message


def test_start_while_recording_is_refused():
    session = _recording()
    ok, message = session.start(10.0)
    assert not ok and 'already recording' in message
    assert session.recording


def test_stop_while_idle_is_refused():
    session = PremapSession(TOPIC)
    ok, message = session.stop(5, _never_called)
    assert not ok and 'not recording' in message


def test_stop_saves_and_passes_the_message_on():
    session = _recording()
    ok, message = session.stop(42, lambda: (True, 'saved /tmp/raw_grid.npz'))
    assert ok and message == 'saved /tmp/raw_grid.npz'
    assert not session.recording


def test_failed_save_keeps_recording_so_stop_can_be_retried():
    session = _recording()
    ok, message = session.stop(42, lambda: (False, 'disk full'))
    assert not ok and message == 'disk full'
    assert session.recording
    assert session.stop(42, lambda: (True, 'saved'))[0]


def test_stop_with_no_frames_saves_nothing_and_succeeds():
    session = _recording()
    ok, message = session.stop(0, _never_called)
    assert ok and 'nothing saved' in message
    assert not session.recording


def test_session_can_record_again_after_a_stop():
    session = _recording()
    session.stop(3, lambda: (True, 'saved'))
    session.cloud_seen(20.0)
    assert session.start(20.0)[0]


@pytest.mark.parametrize('timeout', [0.0, -1.0, float('nan')])
def test_bad_timeout_is_rejected(timeout):
    with pytest.raises(ValueError):
        PremapSession(TOPIC, timeout)
