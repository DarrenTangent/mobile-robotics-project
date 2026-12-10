"""A small 2D world for testing navigation end to end. ROS-free.

- Random arenas that follow the scoring sheet: four corner zones, 3-5
  obstacles at least 0.8 m apart, 12 standees leaning on obstacle faces and at
  least 1 m from any zone, one standee carrying the exit star.
- A car-like robot: forward speed with acceleration and braking limits,
  curvature clamped to the minimum turning radius, no turning on the spot.
- What the other packages would publish: an occupancy grid (Mapping), a point
  cloud of what the camera sees (ZED), viewpoints near obstacles (Mapping),
  and which standees are visible (Perception).
- Referee checks: bumps, and whether the whole car is inside a zone.

Coordinates are the map frame of the shared zone file (Mapping's frame, fixed
to the court): origin at the court corner inside the red zone, +x towards
yellow, +y towards green.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

Rect = Tuple[float, float, float, float]  # x0, y0, x1, y1
COLOURS = ("red", "blue", "green", "yellow")
CLASSES = ("SAFE", "INJURED", "HOSTAGE", "THREAT")


# --------------------------------------------------------------------------- geometry
def rect_distance(a: Rect, b: Rect) -> float:
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return math.hypot(dx, dy)


def rect_center(r: Rect) -> tuple[float, float]:
    return (r[0] + r[2]) / 2, (r[1] + r[3]) / 2


@dataclass(frozen=True)
class Vehicle:
    length: float = 0.40
    width: float = 0.30
    base_link_to_center: float = 0.085
    minimum_turning_radius: float = 0.9
    max_linear_vel: float = 0.5
    max_accel: float = 0.5
    max_decel: float = 0.8
    backup_speed: float = 0.05

    def corners(self, pose, pad: float = 0.0) -> np.ndarray:
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        f = self.base_link_to_center + self.length / 2 + pad
        r = self.base_link_to_center - self.length / 2 - pad
        h = self.width / 2 + pad
        local = np.array([(f, h), (f, -h), (r, -h), (r, h)])
        return np.column_stack((x + c * local[:, 0] - s * local[:, 1], y + s * local[:, 0] + c * local[:, 1]))

    def samples(self, pose, pad: float = 0.0, step: float = 0.03) -> np.ndarray:
        """Points covering the footprint (edges and interior)."""
        x, y, yaw = pose
        f = self.base_link_to_center + self.length / 2 + pad
        r = self.base_link_to_center - self.length / 2 - pad
        h = self.width / 2 + pad
        u = np.linspace(r, f, max(2, int((f - r) / step) + 1))
        v = np.linspace(-h, h, max(2, int(2 * h / step) + 1))
        uu, vv = np.meshgrid(u, v)
        c, s = math.cos(yaw), math.sin(yaw)
        return np.column_stack((x + c * uu.ravel() - s * vv.ravel(), y + s * uu.ravel() + c * vv.ravel()))


def _inside_any(points: np.ndarray, rects) -> np.ndarray:
    hit = np.zeros(len(points), dtype=bool)
    for x0, y0, x1, y1 in rects:
        hit |= (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    return hit


# --------------------------------------------------------------------------- arena
@dataclass
class Arena:
    court: Rect
    zones: dict[str, Rect]
    start_zone: str
    obstacles: list[Rect]
    standees: list[Rect]
    standee_classes: list[str]
    star: int                      # index into standees
    exit_colour: str
    groups: list[list[Rect]] = field(default_factory=list)

    @property
    def solid(self) -> list[Rect]:
        return self.obstacles + self.standees

    def in_court(self, points: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.court
        return (points[:, 0] > x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] < y1)


def _standee_on_face(o: Rect, face: int, size=(0.4, 0.1), gap: float = 0.01) -> Rect:
    w, d = size
    cx, cy = rect_center(o)
    if face == 0:
        return (o[2] + gap, cy - w / 2, o[2] + gap + d, cy + w / 2)
    if face == 1:
        return (o[0] - gap - d, cy - w / 2, o[0] - gap, cy + w / 2)
    if face == 2:
        return (cx - w / 2, o[3] + gap, cx + w / 2, o[3] + gap + d)
    return (cx - w / 2, o[1] - gap - d, cx + w / 2, o[1] - gap)


def generate_arena(zones: dict[str, Rect], start_zone: str, seed=None, n_obstacles=(3, 5),
                   obstacle_size=(0.3, 0.6), clearance: float = 0.8, zone_clearance: float = 1.0,
                   wall_clearance: float = 0.8, n_standees: int = 12) -> Arena:
    """Random arena inside the bounding box of the four zones (they sit in the corners)."""
    rng = np.random.default_rng(seed)
    b = np.array(list(zones.values()))
    court = (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()))
    for _ in range(200):
        n = int(rng.integers(n_obstacles[0], n_obstacles[1] + 1))
        per = [n_standees // n + (1 if i < n_standees % n else 0) for i in range(n)]
        if max(per) > 4:
            continue
        groups: list[list[Rect]] = []
        for k in range(n):
            for _try in range(400):
                sx, sy = rng.uniform(*obstacle_size, size=2)
                cx = rng.uniform(court[0] + wall_clearance + 0.6, court[2] - wall_clearance - 0.6)
                cy = rng.uniform(court[1] + wall_clearance + 0.6, court[3] - wall_clearance - 0.6)
                o = (cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2)
                faces = rng.permutation(4)[:per[k]]
                group = [o] + [_standee_on_face(o, int(f)) for f in faces]
                if not all(court[0] + wall_clearance <= r[0] and r[2] <= court[2] - wall_clearance
                           and court[1] + wall_clearance <= r[1] and r[3] <= court[3] - wall_clearance for r in group):
                    continue
                if any(rect_distance(r, z) < zone_clearance for r in group for z in zones.values()):
                    continue
                if any(rect_distance(r, q) < clearance for r in group for g in groups for q in g):
                    continue
                groups.append(group)
                break
            else:
                break
        if len(groups) == n:
            obstacles = [g[0] for g in groups]
            standees = [r for g in groups for r in g[1:]]
            exits = [c for c in zones if c != start_zone]
            return Arena(court, dict(zones), start_zone, obstacles, standees,
                         [CLASSES[int(i)] for i in rng.integers(0, 4, len(standees))],
                         int(rng.integers(len(standees))), exits[int(rng.integers(len(exits)))], groups)
    raise RuntimeError("could not place obstacles; check the zone bounds")


def occupancy(arena: Arena, resolution: float = 0.05, margin: float = 0.5):
    """OccupancyGrid data like Mapping's: walls and objects 100, court 0, outside -1.
    Returns (grid int8 [rows, cols], origin_x, origin_y)."""
    x0, y0, x1, y1 = arena.court
    ox, oy = x0 - margin, y0 - margin
    cols = int(math.ceil((x1 - x0 + 2 * margin) / resolution))
    rows = int(math.ceil((y1 - y0 + 2 * margin) / resolution))
    xs = ox + (np.arange(cols) + 0.5) * resolution
    ys = oy + (np.arange(rows) + 0.5) * resolution
    px, py = np.meshgrid(xs, ys)
    pts = np.column_stack((px.ravel(), py.ravel()))
    grid = np.full(rows * cols, -1, dtype=np.int8)
    grid[arena.in_court(pts)] = 0
    wall = 2 * resolution
    walls = [(x0 - wall, y0 - wall, x1 + wall, y0), (x0 - wall, y1, x1 + wall, y1 + wall),
             (x0 - wall, y0, x0, y1), (x1, y0, x1 + wall, y1)]
    # Cells touched by an object, not just cells whose centre is inside it.
    grown = [(r[0] - resolution / 2, r[1] - resolution / 2, r[2] + resolution / 2, r[3] + resolution / 2)
             for r in arena.solid]
    grid[_inside_any(pts, walls + grown)] = 100
    return grid.reshape(rows, cols), float(ox), float(oy)


# --------------------------------------------------------------------------- car
@dataclass
class CarState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0

    @property
    def pose(self):
        return (self.x, self.y, self.yaw)


def step_car(state: CarState, vehicle: Vehicle, cmd_v: float, cmd_w: float, dt: float) -> CarState:
    """Car-like motion: speed follows the command within accel/brake limits; the path
    curvature is cmd_w / cmd_v clamped to the minimum turning radius. No command turns
    the car while it stands still."""
    target = min(max(cmd_v, -vehicle.backup_speed), vehicle.max_linear_vel * 1.2)
    if abs(target) > abs(state.v) and target * state.v >= 0:
        dv = min(abs(target - state.v), vehicle.max_accel * dt)
    else:
        dv = min(abs(target - state.v), vehicle.max_decel * dt)
    v = state.v + math.copysign(dv, target - state.v)
    k_max = 1.0 / vehicle.minimum_turning_radius
    k = 0.0 if abs(cmd_v) < 1e-3 else max(-k_max, min(k_max, cmd_w / cmd_v))
    ds = 0.5 * (state.v + v) * dt
    yaw = state.yaw + k * ds
    mid = state.yaw + 0.5 * k * ds
    return CarState(state.x + ds * math.cos(mid), state.y + ds * math.sin(mid),
                    math.remainder(yaw, 2 * math.pi), v)


def collides(arena: Arena, vehicle: Vehicle, pose) -> bool:
    pts = vehicle.samples(pose)
    return bool(np.any(_inside_any(pts, arena.solid)) or not np.all(arena.in_court(pts)))


def whole_car_in(zone: Rect, vehicle: Vehicle, pose) -> bool:
    c = vehicle.corners(pose)
    return bool(np.all((c[:, 0] > zone[0]) & (c[:, 0] < zone[2]) & (c[:, 1] > zone[1]) & (c[:, 1] < zone[3])))


# --------------------------------------------------------------------------- sensing
def in_view(pose, point, fov_deg: float = 110.0, max_range: float = 3.0) -> bool:
    dx, dy = point[0] - pose[0], point[1] - pose[1]
    if math.hypot(dx, dy) > max_range:
        return False
    return abs(math.remainder(math.atan2(dy, dx) - pose[2], 2 * math.pi)) <= math.radians(fov_deg) / 2


def _outline(rect: Rect, spacing: float) -> np.ndarray:
    x0, y0, x1, y1 = rect
    nx, ny = max(2, int((x1 - x0) / spacing) + 1), max(2, int((y1 - y0) / spacing) + 1)
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    return np.vstack((np.column_stack((xs, np.full(nx, y0))), np.column_stack((xs, np.full(nx, y1))),
                      np.column_stack((np.full(ny, x0), ys)), np.column_stack((np.full(ny, x1), ys))))


class CloudModel:
    """Points a forward camera would return, in the base_link frame (x forward, z up)."""

    def __init__(self, arena: Arena, spacing: float = 0.05, heights=(0.1, 0.3)):
        x0, y0, x1, y1 = arena.court
        pts = [_outline(r, spacing) for r in arena.solid] + [_outline((x0, y0, x1, y1), spacing)]
        self.world = np.vstack(pts)
        self.heights = heights

    def points(self, pose, fov_deg: float = 110.0, max_range: float = 3.0, min_range: float = 0.3) -> np.ndarray:
        x, y, yaw = pose
        d = self.world - (x, y)
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        rng = np.hypot(bx, by)
        keep = (rng <= max_range) & (rng >= min_range) & (np.abs(np.arctan2(by, bx)) <= math.radians(fov_deg) / 2)
        bx, by = bx[keep], by[keep]
        return np.vstack([np.column_stack((bx, by, np.full(len(bx), h))) for h in self.heights]).astype(np.float32)


def viewpoints(arena: Arena, vehicle: Vehicle, standoff: float = 1.0, clearance: float = 0.25):
    """Poses facing each obstacle group from 1 m beyond its edge, where the padded car is
    free and outside every zone (what Mapping's viewpoint manager provides)."""
    out = []
    for group in arena.groups:
        gx0 = min(r[0] for r in group)
        gy0 = min(r[1] for r in group)
        gx1 = max(r[2] for r in group)
        gy1 = max(r[3] for r in group)
        cx, cy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
        reach = max(gx1 - gx0, gy1 - gy0) / 2 + standoff
        for k in range(8):
            a = k * math.pi / 4
            x, y = cx + reach * math.cos(a), cy + reach * math.sin(a)
            pose = (x, y, math.atan2(cy - y, cx - x))
            pts = vehicle.samples(pose, pad=clearance)
            if np.any(_inside_any(pts, arena.solid)) or not np.all(arena.in_court(pts)):
                continue
            if np.any(_inside_any(vehicle.samples(pose), list(arena.zones.values()))):
                continue
            out.append(pose)
    return out
