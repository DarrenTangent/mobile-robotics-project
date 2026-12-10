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

Throttle steps (speed_steps set, forward only): car_control has no speeds in
between, only throttle steps (stop, 104 for 0.1-0.5 m/s, 105 for 0.5-1.0 m/s),
so a ramp does nothing useful and a command near a step boundary makes the
throttle flicker. Instead:
  - speed-ups go one step at a time, at most once every `step_up_delay` s, and
    only while the controller still wants the faster step;
  - slow-downs and stops happen at once;
  - a command less than `step_hysteresis` below the current step's boundary
    keeps the current step (no flicker on the boundary);
  - every moving command lands inside a step, never in the driver's 0-0.1 m/s
    "keep the last throttle" gap.
Reverse has the same steps (the car reverses as fast as it drives forwards),
mirrored. Going from forward to reverse or back always stops first.

Blind reversing (there is no rear camera): reverse speed is capped at
max_reverse_velocity and, with throttle steps, never goes above the slowest
step. Once the car has reversed max_reverse_distance (from the localisation
pose) or for max_reverse_time, it is stopped until the controller drives
forwards again: a backstop behind Nav2's BackUp, which on Foxy never times out.

Steering (steering_time_constant > 0): the curvature goes through a low-pass
filter, so 20 Hz wobble from the controller does not shake the servo. It is
reset when the car is stopped, so a start uses the controller's steering at once.

Fewer needless stops:
  - pose_grace: a too-uncertain pose has to last this long before it stops the
    car (one noisy message does not). Stale or malformed poses stop it at once;
  - resume_delay: after any safety stop the car waits this long with everything
    healthy before moving again, so it does not stop-go-stop on a flickering check.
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
    # Throttle steps (see the module docstring). Empty = continuous speeds (ramp).
    speed_steps: list = field(default_factory=list)  # m/s, ascending: where the driver's throttle step changes
    step_up_delay: float = 0.0     # s between speed-ups by one step
    step_hysteresis: float = 0.0   # m/s below a boundary that still keeps the faster step
    step_inset: float = 0.01       # m/s: sent speeds stay this far inside a step, never on a boundary
    steering_time_constant: float = 0.0  # s, low-pass on curvature; 0 = off
    pose_grace: float = 0.0        # s a too-uncertain pose may last before stopping
    # Blind reversing (no rear camera). 0 = no limit.
    max_reverse_velocity: float = 0.0   # m/s; 0 = same as max_velocity
    max_reverse_distance: float = 0.0   # m reversed in one go (measured on the pose) before stopping
    max_reverse_time: float = 0.0       # s reversing in one go before stopping (if no pose position)
    resume_delay: float = 0.0      # s healthy after a safety stop before moving again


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
        self.pose_bad_since = None   # when the pose became too uncertain (pose_grace)
        self.problem_time = None     # last time a check failed (resume_delay)
        self.last_problem = None
        self.throttle_step = 0       # step in use: 0 stopped, k = between speed_steps[k-1] and speed_steps[k]
        self.faster_since = None     # since when the controller has wanted a faster step
        self.pose_xy = None          # latest localisation position (reverse distance)
        self.reverse_since = None    # when the controller started asking to reverse
        self.reverse_from = None     # where the car was then

    def problem(self, now: float, v: float | None = None) -> str | None:
        """Why the car must not move, or None. v: the linear speed about to be sent;
        the stop box blocks only forward motion (v > 0). v None (reporting) includes it.
        After a failed check the car stays stopped for resume_delay."""
        raw = self._check(now, v)
        if raw:
            self.problem_time, self.last_problem = now, raw
            return raw
        if self.problem_time is not None and now - self.problem_time < self.s.resume_delay:
            return f"waiting {self.s.resume_delay:g} s after: {self.last_problem}"
        return None

    def _check(self, now: float, v: float | None) -> str | None:
        if self.pose_time is None:
            return self.pose_issue
        if now - self.pose_time > self.s.pose_timeout:
            return f"pose is {now - self.pose_time:.1f} s old"
        if self.pose_issue and not self._in_pose_grace(now):
            return self.pose_issue
        if (self.target[0] if v is None else v) < 0:
            reverse = self._reverse_problem(now)
            if reverse:
                return reverse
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

    def on_pose(self, now: float, cov, xy=None) -> None:
        """xy: the pose position, for the reverse distance limit (None: time limit only)."""
        self.pose_time = now
        self.pose_xy = xy
        self.pose_issue = pose_problem(cov, self.s.max_xy_std, self.s.max_yaw_std)
        if self.pose_issue is None:
            self.pose_bad_since = None
        elif self.pose_bad_since is None:
            self.pose_bad_since = now

    def _reverse_problem(self, now: float):
        """Why reversing must stop now (no rear camera), or None."""
        if self.reverse_since is None:
            return None
        s = self.s
        if s.max_reverse_distance > 0 and self.reverse_from is not None and self.pose_xy is not None:
            d = math.hypot(self.pose_xy[0] - self.reverse_from[0], self.pose_xy[1] - self.reverse_from[1])
            if d > s.max_reverse_distance:
                return (f"reversed more than {s.max_reverse_distance:g} m blind (no rear camera): "
                        "stopped until it drives forwards")
        if s.max_reverse_time > 0 and now - self.reverse_since > s.max_reverse_time:
            return (f"reversing for more than {s.max_reverse_time:g} s blind (no rear camera): "
                    "stopped until it drives forwards")
        return None

    def _track_reverse(self, now: float, v: float) -> None:
        """A reverse request starts a new blind-reversing budget; anything else ends it."""
        if v < 0:
            if self.reverse_since is None:
                self.reverse_since, self.reverse_from = now, self.pose_xy
        else:
            self.reverse_since = self.reverse_from = None

    def _in_pose_grace(self, now: float) -> bool:
        """A too-uncertain pose is tolerated for pose_grace; a malformed one never is."""
        return (self.pose_issue != "covariance malformed" and self.pose_bad_since is not None
                and now - self.pose_bad_since < self.s.pose_grace)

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
        self._track_reverse(now, cmd[0])
        out = self._smoothed(now, cmd)
        return self._send(now, ZERO if self.problem(now, out[0]) else out)

    def on_tick(self, now: float) -> tuple[float, float] | None:
        """Periodic check; returns a command to send, or None to stay quiet."""
        if self.problem(now, self.last_sent[0]):  # v 0: the stop box only matters for forward motion
            return self._send(now, ZERO)
        stale = self.cmd_time is None or now - self.cmd_time > self.s.cmd_timeout
        if stale:
            self.target = ZERO
            self._track_reverse(now, 0.0)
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
        return self.s.max_accel > 0 or bool(self.s.speed_steps) or self.s.steering_time_constant > 0

    def _send(self, now: float, out: tuple[float, float]) -> tuple[float, float]:
        self.last_sent = out
        self.step_time = now
        if out[0] <= 0:
            self.throttle_step, self.faster_since = 0, None
        return out

    def _smoothed(self, now: float, cmd: tuple[float, float]) -> tuple[float, float]:
        if not self.smoothing:
            return cmd
        v_target, w_target = cmd
        if self.s.max_velocity > 0:
            v_target = max(-self.s.max_velocity, min(self.s.max_velocity, v_target))
        if self.s.max_reverse_velocity > 0:
            v_target = max(-self.s.max_reverse_velocity, v_target)
        v0 = self.last_sent[0]
        # A long pause counts as one control period, so a restart still ramps from zero.
        dt = 0.0 if self.step_time is None else min(max(now - self.step_time, 0.0), 0.1)
        self._steer(dt, w_target / cmd[0] if abs(v_target) > 1e-3 and abs(cmd[0]) > 1e-3 else None)
        if self.s.speed_steps:
            if v0 * v_target < 0:
                v = 0.0  # changing direction: stop first, then start from zero
            elif v_target < 0:
                v = -self._stepped(now, -v_target, top_step=1)  # blind: slowest reverse step only
            else:
                v = self._stepped(now, v_target)
        elif self.s.max_accel > 0:
            speeding_up = abs(v_target) > abs(v0) and v_target * v0 >= 0
            step = (self.s.max_accel if speeding_up else (self.s.max_decel or self.s.max_accel)) * dt
            v = v0 + max(-step, min(step, v_target - v0))
        else:
            v = v_target
        if abs(v) < 1e-6:
            return ZERO
        return (v, self.curvature * v)

    def _steer(self, dt: float, wanted) -> None:
        """Low-pass the curvature toward the controller's (None: keep it). Stopped: no lag."""
        if wanted is None:
            return
        tau = self.s.steering_time_constant
        if tau > 0 and self.last_sent != ZERO:
            self.curvature += dt / (tau + dt) * (wanted - self.curvature)
        else:
            self.curvature = wanted

    def _stepped(self, now: float, v_target: float, top_step: int = 0) -> float:
        """Speed (>= 0, either direction) to send with a stepped throttle (see the module docstring).
        top_step > 0: never above that step."""
        steps, inset = self.s.speed_steps, self.s.step_inset
        if v_target <= 0:
            self.throttle_step, self.faster_since = 0, None
            return 0.0
        wanted = max(1, sum(1 for b in steps if b <= v_target))
        if top_step > 0:
            wanted = min(wanted, top_step)
        step = max(self.throttle_step, 1)   # a start goes straight to the lowest step
        if wanted > step:
            if self.faster_since is None:
                self.faster_since = now
            if now - self.faster_since >= self.s.step_up_delay:
                step += 1
                self.faster_since = now if wanted > step else None
        else:
            self.faster_since = None
            while step > wanted and v_target < steps[step - 1] - self.s.step_hysteresis:
                step -= 1
        self.throttle_step = step
        low = steps[step - 1] + inset
        high = steps[step] - inset if step < len(steps) else math.inf
        return min(max(v_target, low), high)
