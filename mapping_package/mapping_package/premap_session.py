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
Start and stop rules for premap recording (the mapping/premap_* contract).

The Mission Controller calls ``mapping/premap_start`` when the operator
starts premapping and ``mapping/premap_stop`` when they stop
(first_responder_interfaces/README.md, "Premapping").  The contract:

- start answers ``success`` once recording, or ``success: false`` with a
  reason, for example no point cloud; a start while recording is refused;
- stop answers once the recording is saved, with the file path or a short
  summary in ``message``; a stop while not recording is refused;
- after a refused stop the controller keeps premapping so the operator can
  retry, so a failed save leaves the session recording.

This class holds only that state; premap_builder_node.py does the ROS and
grid work.  Times are seconds on any monotonic clock.
"""

from __future__ import annotations

from typing import Callable

# A start is refused unless a cloud arrived this recently.  The ZED cloud
# comes at about 10 Hz, so 1 s is ten missed clouds.
CLOUD_TIMEOUT_S = 1.0


class PremapSession:
    """Whether premap recording is on, and the replies to start and stop."""

    def __init__(self, cloud_topic: str, cloud_timeout_s: float = CLOUD_TIMEOUT_S) -> None:
        """
        Make an idle session.

        Inputs:  the cloud topic (for messages) and how recent a cloud must
                 be for a start to be accepted, in seconds (> 0).
        Outputs: none.
        Errors:  ValueError for a timeout that is not > 0.
        """
        if not cloud_timeout_s > 0.0:
            raise ValueError(f'cloud_timeout_s must be > 0, got {cloud_timeout_s}')
        self._topic = cloud_topic
        self._timeout = cloud_timeout_s
        self._last_cloud: float | None = None
        self.recording = False

    def cloud_seen(self, now: float) -> None:
        """Note that a point cloud arrived at ``now``."""
        self._last_cloud = now

    def start(self, now: float) -> tuple[bool, str]:
        """
        Start recording if allowed.

        Inputs:  the current time.
        Outputs: (success, message).  On success ``recording`` is True and
                 the caller must begin a fresh grid.
        """
        if self.recording:
            return False, 'already recording; call mapping/premap_stop first'
        if self._last_cloud is None:
            return False, f'no point cloud received on {self._topic}'
        age = now - self._last_cloud
        if age > self._timeout:
            return False, f'no point cloud on {self._topic} for {age:.1f} s'
        self.recording = True
        return True, f'recording from {self._topic}'

    def stop(self, frames: int, save: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
        """
        Stop recording and save.

        Inputs:  the number of frames in the grid, and the save function,
                 which returns (success, message).
        Outputs: (success, message).  With no frames nothing is saved (an
                 earlier file is not overwritten with an empty grid) and the
                 stop succeeds, so a dead camera cannot hold the controller in
                 premapping.  When the save fails the session keeps
                 recording, as the controller does, so the stop can be
                 retried.
        """
        if not self.recording:
            return False, 'not recording; call mapping/premap_start first'
        if frames == 0:
            self.recording = False
            return True, 'stopped; no frames were recorded, nothing saved'
        ok, message = save()
        if ok:
            self.recording = False
        return ok, message
