"""2D costmap built from an occupancy grid, with Nav2-style cost values.

Layout follows nav_msgs/OccupancyGrid: data[row = y index, col = x index],
origin = world (x, y) of the lower-left corner of cell (0, 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import CostmapConfig

FREE = 0
MAX_NON_OBSTACLE = 252
INSCRIBED = 253
LETHAL = 254
UNKNOWN = 255


@dataclass
class Costmap:
    data: np.ndarray              # uint8 costs, shape (height, width)
    resolution: float
    origin: tuple[float, float]
    obstacle_distance: np.ndarray  # m to the nearest obstacle cell (inf beyond inflation radius)
    allow_unknown: bool = False

    @property
    def height(self) -> int:
        return self.data.shape[0]

    @property
    def width(self) -> int:
        return self.data.shape[1]

    def world_to_cell(self, x, y):
        ix = np.floor((np.asarray(x) - self.origin[0]) / self.resolution).astype(int)
        iy = np.floor((np.asarray(y) - self.origin[1]) / self.resolution).astype(int)
        return ix, iy

    def cell_to_world(self, ix, iy):
        return (self.origin[0] + (np.asarray(ix) + 0.5) * self.resolution,
                self.origin[1] + (np.asarray(iy) + 0.5) * self.resolution)

    def in_bounds(self, ix, iy):
        return (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)

    def is_blocked_value(self, values: np.ndarray) -> np.ndarray:
        """Cells the footprint may never touch: lethal, keep-out, and (usually) unknown."""
        blocked = values == LETHAL
        if not self.allow_unknown:
            blocked |= values == UNKNOWN
        return blocked

    @classmethod
    def from_occupancy(cls, occupancy: np.ndarray, resolution: float, origin: tuple[float, float],
                       cfg: CostmapConfig, inscribed_radius: float) -> "Costmap":
        """occupancy: int array, -1 unknown, 0..100 probability of occupied."""
        occ = np.asarray(occupancy)
        obstacle = occ >= cfg.lethal_threshold
        unknown = occ < 0
        dist = distance_to_obstacles(obstacle, resolution, cfg.inflation_radius)

        data = np.zeros(occ.shape, dtype=np.uint8)
        inflated = np.isfinite(dist)
        decay = MAX_NON_OBSTACLE * np.exp(-cfg.cost_scaling_factor * np.maximum(dist - inscribed_radius, 0))
        data[inflated] = np.clip(decay[inflated], 1, MAX_NON_OBSTACLE).astype(np.uint8)
        data[inflated & (dist <= inscribed_radius)] = INSCRIBED
        data[unknown] = UNKNOWN
        data[obstacle] = LETHAL
        return cls(data=data, resolution=resolution, origin=origin, obstacle_distance=dist,
                   allow_unknown=cfg.allow_unknown)

    def with_keepout(self, rects) -> "Costmap":
        """Copy with each (xmin, ymin, xmax, ymax) world rectangle marked LETHAL.

        Like the Nav2 keepout filter: lethal, but not inflated.
        """
        data = self.data.copy()
        for xmin, ymin, xmax, ymax in rects:
            ix0, iy0 = self.world_to_cell(xmin, ymin)
            ix1, iy1 = self.world_to_cell(xmax - 1e-9, ymax - 1e-9)
            ix0, iy0 = max(int(ix0), 0), max(int(iy0), 0)
            ix1, iy1 = min(int(ix1), self.width - 1), min(int(iy1), self.height - 1)
            data[iy0:iy1 + 1, ix0:ix1 + 1] = LETHAL
        return Costmap(data=data, resolution=self.resolution, origin=self.origin,
                       obstacle_distance=self.obstacle_distance, allow_unknown=self.allow_unknown)


def distance_to_obstacles(mask: np.ndarray, resolution: float, max_dist: float) -> np.ndarray:
    """Euclidean distance (m) from each cell to the nearest True cell, inf beyond max_dist."""
    h, w = mask.shape
    dist = np.full(mask.shape, np.inf)
    r = int(np.ceil(max_dist / resolution))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = np.hypot(dx, dy) * resolution
            if d > max_dist:
                continue
            # dst cell (y, x) sees src cell (y + dy, x + dx)
            ys, ye = max(0, -dy), min(h, h - dy)
            xs, xe = max(0, -dx), min(w, w - dx)
            if ys >= ye or xs >= xe:
                continue
            src = mask[ys + dy:ye + dy, xs + dx:xe + dx]
            view = dist[ys:ye, xs:xe]
            np.minimum(view, np.where(src, d, np.inf), out=view)
    return dist
