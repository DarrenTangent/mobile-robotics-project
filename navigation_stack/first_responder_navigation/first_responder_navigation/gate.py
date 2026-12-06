"""Decision logic of the localisation watchdog (the last gate before the car). ROS-free.

The car is allowed to move only while all of these hold:
  - the localisation pose is fresh and its covariance is small;
  - the camera point cloud is fresh (Humble's Collision Monitor ignores stale
    data instead of stopping, so this gate does it);
  - commands keep arriving: the car driver holds the last command, so if the
    navigation stack dies mid-drive this gate sends zero instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def pose_problem(cov, max_xy_std: float, max_yaw_std: float) -> str | None:
    """None if the covariance is acceptable. cov: row-major 6x6 (x, y, z, roll, pitch, yaw)."""
    if len(cov) != 36 or not all(math.isfinite(c) for c in cov):
        return "covariance malformed"
    xy_std = math.sqrt(max(cov[0], cov[7], 0.0))
    yaw_std = math.sqrt(max(cov[35], 0.0))
    if xy_std > max_xy_std:
        return f"xy std {xy_std:.2f} m > {max_xy_std} m"
    if yaw_std > max_yaw_std:
        return f"yaw std {yaw_std:.2f} rad > {max_yaw_std} rad"
    return None


@dataclass
class GateSettings:
    max_xy_std: float = 0.15
    max_yaw_std: float = 0.20
    pose_timeout: float = 1.0
    cloud_timeout: float = 1.0     # 0 disables the camera check
    cmd_timeout: float = 0.5


ZERO = (0.0, 0.0)


class Gate:
    """Feed it events with their arrival time (s); it says what to send to the car."""

    def __init__(self, s: GateSettings):
        self.s = s
        self.pose_time = None
        self.pose_issue = "no pose received yet"
        self.cloud_time = None
        self.cmd_time = None
        self.last_sent = ZERO

    def problem(self, now: float) -> str | None:
        if self.pose_time is None:
            return self.pose_issue
        if now - self.pose_time > self.s.pose_timeout:
            return f"pose is {now - self.pose_time:.1f} s old"
        if self.pose_issue:
            return self.pose_issue
        if self.s.cloud_timeout > 0:
            if self.cloud_time is None:
                return "no camera point cloud yet"
            if now - self.cloud_time > self.s.cloud_timeout:
                return f"camera point cloud is {now - self.cloud_time:.1f} s old"
        return None

    def on_pose(self, now: float, cov) -> None:
        self.pose_time = now
        self.pose_issue = pose_problem(cov, self.s.max_xy_std, self.s.max_yaw_std)

    def on_cloud(self, now: float) -> None:
        self.cloud_time = now

    def on_cmd(self, now: float, cmd: tuple[float, float]) -> tuple[float, float]:
        """A command arrived; returns what to forward."""
        self.cmd_time = now
        out = ZERO if self.problem(now) else cmd
        self.last_sent = out
        return out

    def on_tick(self, now: float) -> tuple[float, float] | None:
        """Periodic check; returns a command to send, or None to stay quiet."""
        if self.problem(now):
            self.last_sent = ZERO
            return ZERO
        stale = self.cmd_time is None or now - self.cmd_time > self.s.cmd_timeout
        if stale and self.last_sent != ZERO:
            self.last_sent = ZERO   # commands stopped while moving: the driver would keep going
            return ZERO
        return None
