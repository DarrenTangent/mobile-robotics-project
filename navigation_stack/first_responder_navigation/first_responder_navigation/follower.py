"""Route follower that drives forward AND reverse sections of a path. ROS-free.

Foxy's Regulated Pure Pursuit cannot reverse (it would drive a reverse section
forwards), so when routes may reverse (robot.yaml `reversing.planned`) the
behaviour tree sends FollowPath to path_follower_node, which runs this.

How it drives:
  - The path is split into sections where the direction changes (cusps). A
    segment is reverse when it points against the pose's heading; Smac's
    Reeds-Shepp planner gives every pose the car's heading (with smoothing off).
  - Each section is followed with pure pursuit on a lookahead point: ahead of the
    car going forwards, behind it reversing. The curvature formula is the same
    for both; the sign of the speed makes the car back along the arc.
  - At a cusp the car stops, waits `cusp_pause` so it has really stopped, then
    drives the next section.

Because the camera cannot see behind the car:
  - reversing is slow (`reverse_speed`, the slowest reverse throttle step);
  - a path with a reverse section longer than `max_reverse_section` is refused;
  - before every command the arc the car is about to drive is checked against
    the costmap with the whole footprint. Reversing, unknown cells count as
    blocked (nothing has looked there); forwards, the camera will see them.
  - a replanned path that would flip the direction mid-section is skipped (the
    behaviour tree sends a fresh one every second), so the car finishes the
    section it is on instead of stop-going between forward and reverse. A new
    goal is always taken, and so is any path after reset() (goal ended).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DONE = "done"


def angle_diff(a: float, b: float) -> float:
    return math.remainder(a - b, 2 * math.pi)


@dataclass
class Section:
    points: list           # [(x, y, yaw)], consecutive sections share the cusp point
    reverse: bool

    @property
    def length(self) -> float:
        return sum(math.dist(a[:2], b[:2]) for a, b in zip(self.points, self.points[1:]))


def split_sections(points) -> list[Section]:
    """Split a path of (x, y, yaw) into sections of one driving direction."""
    pts = [p for i, p in enumerate(points) if i == 0 or math.dist(p[:2], points[i - 1][:2]) > 1e-6]
    if len(pts) < 2:
        return [Section(list(pts), False)] if pts else []
    sections: list[Section] = []
    for a, b in zip(pts, pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        along = dx * math.cos(a[2]) + dy * math.sin(a[2])
        n = math.hypot(dx, dy)
        if abs(along) < 0.3 * n and sections:   # sideways to the heading: ambiguous, keep the direction
            reverse = sections[-1].reverse
        else:
            reverse = along < 0
        if sections and sections[-1].reverse == reverse:
            sections[-1].points.append(b)
        else:
            sections.append(Section([a, b], reverse))
    return sections


@dataclass
class FollowerSettings:
    forward_speed: float = 0.5
    reverse_speed: float = 0.15        # slow: blind
    lookahead: float = 0.6
    reverse_lookahead: float = 0.4
    min_turning_radius: float = 0.9    # the car's limit: curvature is clamped to it
    slow_radius: float = 1.5           # forwards, turns tighter than this slow the car
    slow_speed: float = 0.15
    approach_dist: float = 0.5         # slow down this far from a cusp or the goal
    min_approach_speed: float = 0.10
    cusp_tolerance: float = 0.15       # m from a cusp that counts as reaching it
    cusp_pause: float = 0.5            # s stopped at a cusp before changing direction
    xy_goal_tolerance: float = 0.30
    yaw_goal_tolerance: float = 1.0
    max_reverse_section: float = 1.0   # m; longer blind reversing is refused
    progress_radius: float = 0.3       # must move this far ...
    progress_time: float = 10.0        # ... within this long
    collision_time: float = 1.0        # s of the arc ahead to check
    min_collision_dist: float = 0.3    # m, at least this far along the arc


@dataclass
class Command:
    v: float
    w: float
    status: str = ""                   # "" driving, DONE, or why it failed
    target: tuple | None = None        # lookahead point (x, y) in the path frame
    reverse: bool = False
    remaining: float = 0.0             # path length left (m)

    @property
    def failed(self) -> bool:
        return self.status not in ("", DONE)


@dataclass
class Grid:
    """Costmap as OccupancyGrid values: 0-98 cost, 99 inscribed, 100 lethal, -1 unknown."""
    data: np.ndarray                   # (height, width)
    origin_x: float
    origin_y: float
    resolution: float
    lethal: int = 100

    def values(self, xy: np.ndarray) -> np.ndarray:
        """Cell values at points (N, 2); outside the grid reads as unknown."""
        col = np.floor((xy[:, 0] - self.origin_x) / self.resolution).astype(int)
        row = np.floor((xy[:, 1] - self.origin_y) / self.resolution).astype(int)
        h, w = self.data.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        out = np.full(len(xy), -1, dtype=int)
        out[inside] = self.data[row[inside], col[inside]]
        return out


def footprint_samples(polygon, spacing: float = 0.05) -> np.ndarray:
    """Points along the footprint outline (base_link), every `spacing` m."""
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    pts = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / spacing)))
        pts += [a + (b - a) * k / n for k in range(n)]
    return np.array(pts)


def arc_poses(pose, kappa: float, distance: float, step: float = 0.05, reverse: bool = False):
    """Poses along an arc of curvature kappa, `distance` m forwards (or backwards)."""
    x, y, yaw = pose
    sign = -1.0 if reverse else 1.0
    out = []
    n = max(1, int(math.ceil(distance / step)))
    for k in range(1, n + 1):
        s = sign * distance * k / n
        if abs(kappa) < 1e-9:
            out.append((x + s * math.cos(yaw), y + s * math.sin(yaw), yaw))
        else:
            th = yaw + kappa * s
            out.append((x + (math.sin(th) - math.sin(yaw)) / kappa,
                        y - (math.cos(th) - math.cos(yaw)) / kappa, th))
    return out


def arc_blocked(grid: Grid, pose, kappa: float, distance: float, outline: np.ndarray, reverse: bool,
                unknown_blocks: bool | None = None) -> bool:
    """True if the footprint touches a lethal cell along the arc (pose in the grid's frame).
    unknown_blocks (default: when reversing): unknown cells block too, since nothing has looked there."""
    if unknown_blocks is None:
        unknown_blocks = reverse
    for x, y, yaw in arc_poses(pose, kappa, distance, reverse=reverse):
        c, s = math.cos(yaw), math.sin(yaw)
        pts = outline @ np.array([[c, s], [-s, c]]) + (x, y)
        v = grid.values(pts)
        if np.any(v >= grid.lethal) or (unknown_blocks and np.any(v < 0)):
            return True
    return False


@dataclass
class Follower:
    s: FollowerSettings = field(default_factory=FollowerSettings)

    def __post_init__(self):
        self.sections: list[Section] = []
        self.index = 0             # section being driven
        self.near = 0              # nearest point in it
        self.pause_until = None
        self.xy_reached = False
        self.progress_pose = None
        self.progress_time = None

    # ------------------------------------------------------------------ paths
    def set_path(self, points, now: float) -> str | None:
        """Take a new path (x, y, yaw). Returns why it is refused, or None."""
        sections = split_sections(points)
        if not sections:
            return "empty path"
        for sec in sections:
            if sec.reverse and sec.length > self.s.max_reverse_section + 1e-6:
                return (f"path reverses {sec.length:.2f} m in one go, more than max_reverse_section "
                        f"{self.s.max_reverse_section:g} m (no rear camera); raise reversing.penalty")
        new_goal = not self.sections or math.dist(self.sections[-1].points[-1][:2], points[-1][:2]) > 0.05
        flips = (self.sections and self.pause_until is None
                 and sections[0].reverse != self.sections[self.index].reverse)
        if flips and not new_goal:
            return None   # finish the section the car is on; a fresh path follows within a second
        self.sections, self.index, self.near = sections, 0, 0
        if new_goal:
            self.xy_reached = False
            self.progress_pose, self.progress_time = None, now
        return None

    def reset(self) -> None:
        """The goal ended (done, failed or cancelled): the next path is taken whatever it is."""
        self.__post_init__()
    @property
    def remaining(self) -> float:
        if not self.sections:
            return 0.0
        sec = self.sections[self.index]
        rest = sum(math.dist(a[:2], b[:2]) for a, b in zip(sec.points[self.near:], sec.points[self.near + 1:]))
        return rest + sum(s.length for s in self.sections[self.index + 1:])

    # ------------------------------------------------------------------ driving
    def step(self, now: float, pose, blocked=None) -> Command:
        """pose (x, y, yaw) in the path frame. blocked(kappa, distance, reverse) -> bool checks
        the arc against the costmap (None: no check)."""
        if not self.sections:
            return Command(0.0, 0.0, "no path")
        problem = self._progress(now, pose)
        if problem:
            return Command(0.0, 0.0, problem)
        sec = self.sections[self.index]
        last = self.index == len(self.sections) - 1
        self._update_near(sec, pose)
        end = sec.points[-1]
        to_end = self._along_to_end(sec, pose)

        if last:
            if math.dist(pose[:2], end[:2]) <= self.s.xy_goal_tolerance:
                self.xy_reached = True
            if self.xy_reached and abs(angle_diff(pose[2], end[2])) <= self.s.yaw_goal_tolerance:
                return Command(0.0, 0.0, DONE)
        elif self.pause_until is None and to_end <= self.s.cusp_tolerance:
            self.pause_until = now + self.s.cusp_pause   # at the cusp: stop, then change direction
        if self.pause_until is not None:
            if now < self.pause_until:
                return Command(0.0, 0.0, reverse=sec.reverse, remaining=self.remaining)
            self.pause_until = None
            self.index, self.near = self.index + 1, 0
            self.progress_pose, self.progress_time = None, now
            return self.step(now, pose, blocked)

        target = self._lookahead(sec, pose)
        dx, dy = target[0] - pose[0], target[1] - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        xr, yr = c * dx + s * dy, -s * dx + c * dy
        d2 = max(xr * xr + yr * yr, 1e-6)
        k_max = 1.0 / self.s.min_turning_radius
        kappa = max(-k_max, min(k_max, 2.0 * yr / d2))
        speed = self._speed(sec.reverse, kappa, to_end)
        v = -speed if sec.reverse else speed
        if blocked is not None:
            dist = max(self.s.min_collision_dist, speed * self.s.collision_time)
            if blocked(kappa, dist, sec.reverse):
                side = "behind (reversing blind)" if sec.reverse else "ahead"
                return Command(0.0, 0.0, f"collision {side} within {dist:.2f} m", target[:2], sec.reverse)
        return Command(v, v * kappa, "", target[:2], sec.reverse, self.remaining)

    def _speed(self, reverse: bool, kappa: float, to_end: float) -> float:
        if reverse:
            speed = self.s.reverse_speed
        else:
            speed = self.s.forward_speed
            radius = 1.0 / abs(kappa) if abs(kappa) > 1e-9 else math.inf
            if radius < self.s.slow_radius:
                speed = max(self.s.slow_speed, speed * radius / self.s.slow_radius)
        if to_end < self.s.approach_dist:
            speed = min(speed, max(self.s.min_approach_speed, speed * to_end / self.s.approach_dist))
        return speed

    def _update_near(self, sec: Section, pose) -> None:
        """Nearest path point, searching forwards only (so a loop is not skipped)."""
        pts = sec.points
        window = range(self.near, min(len(pts), self.near + 40))
        self.near = min(window, key=lambda i: math.dist(pts[i][:2], pose[:2]))

    def _along_to_end(self, sec: Section, pose) -> float:
        """Path length from the car to the section end; 0 once the car is past the end."""
        pts = sec.points
        last = len(pts) - 1
        if self.near >= last - 1 and last >= 1:   # only near the end: a U-shaped section's start
            a, b = pts[-2], pts[-1]                # can lie "past" its end too
            if (pose[0] - b[0]) * (b[0] - a[0]) + (pose[1] - b[1]) * (b[1] - a[1]) >= 0:
                return 0.0
        if self.near == last:
            return math.dist(pts[last][:2], pose[:2])
        return sum(math.dist(a[:2], b[:2]) for a, b in zip(pts[self.near:], pts[self.near + 1:]))

    def _lookahead(self, sec: Section, pose):
        """First point at least the lookahead from the car, else the section end."""
        dist = self.s.reverse_lookahead if sec.reverse else self.s.lookahead
        for p in sec.points[self.near:]:
            if math.dist(p[:2], pose[:2]) >= dist:
                return p
        return sec.points[-1]

    def _progress(self, now: float, pose) -> str | None:
        if self.pause_until is not None:
            return None
        if self.progress_pose is None or math.dist(pose[:2], self.progress_pose[:2]) > self.s.progress_radius:
            self.progress_pose, self.progress_time = pose, now
            return None
        if now - self.progress_time > self.s.progress_time:
            return (f"no progress: moved less than {self.s.progress_radius:g} m "
                    f"in {self.s.progress_time:g} s")
        return None
