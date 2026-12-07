"""Random test arenas following the 27 Nov scoring sheet (demo and tests only).

Frame: origin at the arena's lower-left inner wall corner, x along `width`,
y along `length`. This is a convenience frame for the prototype. On the day the
world frame is set from the start zone and the car's initial heading, so zone
positions must come from launch parameters, never be hardcoded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from config import ArenaConfig

Rect = tuple[float, float, float, float]  # xmin, ymin, xmax, ymax

CORNERS = ("bottom_left", "bottom_right", "top_left", "top_right")


@dataclass
class Arena:
    cfg: ArenaConfig
    occupancy: np.ndarray        # int8, -1 unknown, 0 free, 100 occupied
    resolution: float
    origin: tuple[float, float]
    zones: dict[str, Rect]       # colour -> rect
    start_zone: str
    obstacles: list[Rect] = field(default_factory=list)
    standees: list[Rect] = field(default_factory=list)

    def zone_center(self, name: str) -> tuple[float, float]:
        x0, y0, x1, y1 = self.zones[name]
        return (x0 + x1) / 2, (y0 + y1) / 2

    @property
    def center(self) -> tuple[float, float]:
        return self.cfg.width / 2, self.cfg.length / 2

    def start_pose(self) -> tuple[float, float, float]:
        """Centre of the start zone, facing the arena centre."""
        x, y = self.zone_center(self.start_zone)
        cx, cy = self.center
        return x, y, math.atan2(cy - y, cx - x)

    def zone_goal_pose(self, name: str) -> tuple[float, float, float]:
        """Centre of a zone, heading pointing into the corner (drive straight in)."""
        x, y = self.zone_center(name)
        cx, cy = self.center
        return x, y, math.atan2(y - cy, x - cx)

    def keepout_rects(self, exit_zone: str | None = None) -> list[Rect]:
        """Every corner zone except the start zone and the chosen exit (if known yet)."""
        return [r for n, r in self.zones.items() if n not in (self.start_zone, exit_zone)]

    def other_zones(self) -> list[str]:
        return [n for n in self.zones if n != self.start_zone]


def corner_zones(cfg: ArenaConfig) -> dict[str, Rect]:
    z, w, l = cfg.zone_size, cfg.width, cfg.length
    corners = {"bottom_left": (0, 0, z, z), "bottom_right": (w - z, 0, w, z),
               "top_left": (0, l - z, z, l), "top_right": (w - z, l - z, w, l)}
    if sorted(cfg.zone_layout.values()) != sorted(CORNERS):
        raise ValueError(f"zone_layout must map each colour to one of {CORNERS}")
    return {colour: corners[corner] for colour, corner in cfg.zone_layout.items()}


def rect_distance(a: Rect, b: Rect) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def _place(rng, size_xy, cfg: ArenaConfig, wall_gap: float, keep_away: list[tuple[list[Rect], float]],
           tries: int = 5000) -> Rect:
    sx, sy = size_xy
    for _ in range(tries):
        x0 = rng.uniform(wall_gap, cfg.width - wall_gap - sx)
        y0 = rng.uniform(wall_gap, cfg.length - wall_gap - sy)
        r = (x0, y0, x0 + sx, y0 + sy)
        if all(rect_distance(r, o) >= gap for rects, gap in keep_away for o in rects):
            return r
    raise RuntimeError("Could not place an object; arena too crowded for these clearances.")


def generate_arena(cfg: ArenaConfig, resolution: float, seed: int | None = None,
                   start_zone: str | None = None, wall_cells: int = 2) -> Arena:
    rng = np.random.default_rng(seed)
    zones = corner_zones(cfg)
    start_zone = start_zone or str(rng.choice(list(zones)))
    zone_rects = list(zones.values())

    obstacles: list[Rect] = []
    for _ in range(int(rng.integers(cfg.num_obstacles[0], cfg.num_obstacles[1] + 1))):
        s = rng.uniform(*cfg.obstacle_size, size=2)
        obstacles.append(_place(rng, s, cfg, cfg.obstacle_wall_clearance,
                                [(obstacles, cfg.obstacle_clearance), (zone_rects, cfg.obstacle_wall_clearance)]))

    standees: list[Rect] = []
    for _ in range(cfg.num_standees):
        w, d = cfg.standee_size
        size = (w, d) if rng.random() < 0.5 else (d, w)
        standees.append(_place(rng, size, cfg, 0.3,
                               [(zone_rects, cfg.standee_zone_clearance),
                                (obstacles, cfg.standee_clearance), (standees, cfg.standee_clearance)]))

    # Rasterise. Grid has a wall border of `wall_cells` around the arena interior.
    pad = wall_cells * resolution
    origin = (-pad, -pad)
    nx = int(round((cfg.width + 2 * pad) / resolution))
    ny = int(round((cfg.length + 2 * pad) / resolution))
    occ = np.zeros((ny, nx), dtype=np.int8)
    occ[:wall_cells, :] = occ[-wall_cells:, :] = 100
    occ[:, :wall_cells] = occ[:, -wall_cells:] = 100
    xs = origin[0] + (np.arange(nx) + 0.5) * resolution
    ys = origin[1] + (np.arange(ny) + 0.5) * resolution
    for x0, y0, x1, y1 in obstacles + standees:
        cols = (xs >= x0) & (xs <= x1)
        rows = (ys >= y0) & (ys <= y1)
        # Make sure even thin objects mark at least one cell.
        if not cols.any():
            cols[np.argmin(np.abs(xs - (x0 + x1) / 2))] = True
        if not rows.any():
            rows[np.argmin(np.abs(ys - (y0 + y1) / 2))] = True
        occ[np.ix_(rows, cols)] = 100

    return Arena(cfg=cfg, occupancy=occ, resolution=resolution, origin=origin, zones=zones,
                 start_zone=start_zone, obstacles=obstacles, standees=standees)
