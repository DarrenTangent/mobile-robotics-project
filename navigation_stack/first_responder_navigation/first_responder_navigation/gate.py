"""Decision logic of the localisation watchdog (the last gate before the car). ROS-free.

The car is allowed to move only while all of these hold:
  - the localisation pose is fresh and its covariance is small;
  - the camera point cloud is fresh (Humble's Collision Monitor ignores stale
    data instead of stopping, so this gate does it);
  - commands keep arriving: the car driver holds the last command, so if the
    navigation stack dies mid-drive this gate sends zero instead;
  - (stop box on, forward motion only) no more than `stop_max_points` camera
    points lie inside the stop box in front of the car. Reversing is still
    allowed: backing away from whatever is in front is the usual way out, and
    BackUp checks the costmap behind the car itself.

Two optional stand-ins for Nav2 parts that Foxy lacks (switched on by the
launch file's `own_filters`, default on for Foxy):
  - stop box: replaces Humble's Collision Monitor stop polygon;
  - smoothing (max_accel > 0): replaces Humble's velocity_smoother. Speed ramps
    at max_accel / max_decel and the commanded curvature (angular / linear) is
    kept, so a slower car still follows the controller's arc and never turns
    tighter than the controller asked. Safety stops are never ramped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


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
    max_velocity: float = 0.0      # m/s, 0 = no cap (smoothing only)
    max_accel: float = 0.0         # m/s^2, 0 disables smoothing
    max_decel: float = 0.0         # m/s^2 (positive)
    stop_box: list = field(default_factory=list)  # flat [x0, y0, x1, y1, ...] in base_link; empty = off
    stop_max_points: int = 3       # stop when MORE than this many points are inside (Collision Monitor's rule)
    stop_min_height: float = 0.05  # m in base_link: ignore the floor
    stop_max_height: float = 1.5
    # Speed-dependent reach (on when stop_decel > 0): only points within the braking
    # distance at the current speed + margin past the front bumper count, never less than
    # stop_min_extension and never beyond stop_box. A crawling car can then turn away from
    # an obstacle 20 cm ahead instead of being frozen next to it.
    stop_bumper_x: float = 0.0     # m, front edge of the padded footprint in base_link
    stop_latency: float = 0.0      # s, command -> wheels
    stop_decel: float = 0.0        # m/s^2; 0 = fixed box
    stop_margin: float = 0.05      # m
    stop_min_extension: float = 0.10  # m past the bumper


def points_in_polygon(xy: np.ndarray, polygon) -> np.ndarray:
    """Boolean mask of the (N, 2) points inside the polygon (flat list of x, y), even-odd rule."""
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), dtype=bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        crosses = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (x < x_cross)
    return inside


def box_hits(points: np.ndarray, s: GateSettings) -> np.ndarray:
    """x (m ahead of base_link) of the points (N, 3) inside the stop box, between the heights."""
    if not s.stop_box or len(points) == 0:
        return np.zeros(0)
    pts = points[np.isfinite(points).all(axis=1)]
    pts = pts[(pts[:, 2] >= s.stop_min_height) & (pts[:, 2] <= s.stop_max_height)]
    return pts[points_in_polygon(pts[:, :2], s.stop_box), 0]


def count_in_box(points: np.ndarray, s: GateSettings) -> int:
    """Points (N, 3) in base_link that are inside the (full) stop box and between the heights."""
    return int(len(box_hits(points, s)))


def stop_reach(v: float, s: GateSettings) -> float:
    """How far past the front bumper obstacles stop the car at speed v (m)."""
    v = abs(v)
    brake = v * s.stop_latency + v * v / (2 * s.stop_decel)
    return max(s.stop_min_extension, brake + s.stop_margin)


FLOAT32 = 7  # sensor_msgs/PointField.FLOAT32


def cloud_xyz(msg, stride: int) -> np.ndarray:
    """(N, 3) float array of every `stride`-th point. Needs float32 x, y, z fields."""
    fields = {f.name: f for f in msg.fields}
    if not all(n in fields and fields[n].datatype == FLOAT32 for n in "xyz"):
        raise ValueError("cloud needs float32 x, y, z fields")
    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype({"names": list("xyz"), "formats": [endian + "f4"] * 3,
                      "offsets": [fields[n].offset for n in "xyz"], "itemsize": msg.point_step})
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    rows = raw[:msg.height * msg.row_step].reshape(msg.height, msg.row_step)[:, :msg.width * msg.point_step]
    pts = np.ascontiguousarray(rows).view(dtype).reshape(-1)[::max(1, stride)]
    return np.stack([pts["x"], pts["y"], pts["z"]], axis=1).astype(float)


def quaternion_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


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
        self.target = ZERO
        self.step_time = None
        self.curvature = 0.0
        self.in_box = 0
        self.hit_x = None  # x of the points in the full box (speed-dependent mode)

    def problem(self, now: float, v: float | None = None) -> str | None:
        """Why the car must not move, or None. v: the linear speed about to be sent;
        the stop box blocks only forward motion (v > 0). v None (reporting) includes it."""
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
        if self.s.stop_box and (v is None or v > 0):
            n = self.blocking_points(self.last_sent[0] if v is None else max(v, self.last_sent[0]))
            if n > self.s.stop_max_points:
                return f"obstacle in the stop box ({n} points): forward blocked, reversing allowed"
        return None

    def on_pose(self, now: float, cov) -> None:
        self.pose_time = now
        self.pose_issue = pose_problem(cov, self.s.max_xy_std, self.s.max_yaw_std)

    def on_cloud(self, now: float, in_box: int = 0, hit_x=None) -> None:
        """A cloud arrived; in_box = count_in_box(...), hit_x = box_hits(...) when the stop box is on."""
        self.cloud_time = now
        self.in_box = in_box
        self.hit_x = None if hit_x is None else np.asarray(hit_x, dtype=float)

    def blocking_points(self, v: float) -> int:
        """Points that stop forward motion at speed v."""
        if self.s.stop_decel <= 0 or self.hit_x is None:
            return self.in_box
        return int(np.count_nonzero(self.hit_x <= self.s.stop_bumper_x + stop_reach(v, self.s)))

    def on_cmd(self, now: float, cmd: tuple[float, float]) -> tuple[float, float]:
        """A command arrived; returns what to forward."""
        self.cmd_time = now
        self.target = cmd
        out = self._smoothed(now, cmd)
        return self._send(now, ZERO if self.problem(now, out[0]) else out)

    def on_tick(self, now: float) -> tuple[float, float] | None:
        """Periodic check; returns a command to send, or None to stay quiet."""
        if self.problem(now, self.last_sent[0]):  # v 0: the stop box only matters for forward motion
            return self._send(now, ZERO)
        stale = self.cmd_time is None or now - self.cmd_time > self.s.cmd_timeout
        if stale:
            self.target = ZERO
            if self.last_sent != ZERO:
                return self._send(now, ZERO)  # commands stopped while moving: the driver would keep going
            return None
        if self.smoothing and self.last_sent != self.target:
            out = self._smoothed(now, self.target)  # keep ramping between commands
            return self._send(now, ZERO if self.problem(now, out[0]) else out)
        return None

    # ------------------------------------------------------------------ smoothing
    @property
    def smoothing(self) -> bool:
        return self.s.max_accel > 0

    def _send(self, now: float, out: tuple[float, float]) -> tuple[float, float]:
        self.last_sent = out
        self.step_time = now
        return out

    def _smoothed(self, now: float, cmd: tuple[float, float]) -> tuple[float, float]:
        if not self.smoothing:
            return cmd
        v_target, w_target = cmd
        if self.s.max_velocity > 0:
            v_target = max(-self.s.max_velocity, min(self.s.max_velocity, v_target))
        if abs(v_target) > 1e-3:
            self.curvature = w_target / cmd[0] if abs(cmd[0]) > 1e-3 else self.curvature
        v0 = self.last_sent[0]
        # A long pause counts as one control period, so a restart still ramps from zero.
        dt = 0.0 if self.step_time is None else min(max(now - self.step_time, 0.0), 0.1)
        speeding_up = abs(v_target) > abs(v0) and v_target * v0 >= 0
        step = (self.s.max_accel if speeding_up else (self.s.max_decel or self.s.max_accel)) * dt
        v = v0 + max(-step, min(step, v_target - v0))
        if abs(v) < 1e-6:
            return ZERO
        return (v, self.curvature * v)
