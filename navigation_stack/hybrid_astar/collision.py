"""Full-footprint collision checking against the costmap.

The car is a padded rectangle, not a circle: checking the real shape is what
lets it fit through the 0.8 m gaps. The footprint is sampled at half-cell
spacing so no blocked cell can slip between samples.
"""

from __future__ import annotations

import math

import numpy as np

from config import VehicleConfig
from costmap import Costmap


def footprint_corners(vehicle: VehicleConfig, padded: bool = True) -> np.ndarray:
    """(4, 2) corners in the base_link frame, x forward, y left."""
    p = vehicle.footprint_padding if padded else 0.0
    half_l, half_w = vehicle.length / 2 + p, vehicle.width / 2 + p
    cx = vehicle.base_link_to_center
    return np.array([[cx + half_l, half_w], [cx - half_l, half_w],
                     [cx - half_l, -half_w], [cx + half_l, -half_w]])


def footprint_polygon(vehicle: VehicleConfig, pose, padded: bool = True) -> np.ndarray:
    """(4, 2) corners in the world frame for pose (x, y, theta)."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    local = footprint_corners(vehicle, padded)
    return local @ np.array([[c, s], [-s, c]]) + (x, y)


class FootprintChecker:
    def __init__(self, costmap: Costmap, vehicle: VehicleConfig):
        self.costmap = costmap
        corners = footprint_corners(vehicle)
        step = costmap.resolution / 2
        xs = np.arange(corners[:, 0].min(), corners[:, 0].max() + 1e-9, step)
        ys = np.arange(corners[:, 1].min(), corners[:, 1].max() + 1e-9, step)
        xs = np.append(xs, corners[:, 0].max())
        ys = np.append(ys, corners[:, 1].max())
        gx, gy = np.meshgrid(xs, ys)
        self.local_points = np.column_stack([gx.ravel(), gy.ravel()])  # (K, 2)

    def _cells(self, pose):
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        px = x + self.local_points[:, 0] * c - self.local_points[:, 1] * s
        py = y + self.local_points[:, 0] * s + self.local_points[:, 1] * c
        return self.costmap.world_to_cell(px, py)

    def is_free(self, pose) -> bool:
        """True if the whole padded footprint is inside the map and touches no blocked cell."""
        ix, iy = self._cells(pose)
        if not np.all(self.costmap.in_bounds(ix, iy)):
            return False
        return not np.any(self.costmap.is_blocked_value(self.costmap.data[iy, ix]))

    def path_is_free(self, poses) -> bool:
        return all(self.is_free(p) for p in poses)
