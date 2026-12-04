"""Corner zones in the map frame and the keep-out mask for Nav2's KeepoutFilter.

Zone positions come from launch parameters (arena origin, size and which
colour is in which corner); nothing about the exit is hardcoded. Before the
exit is known every non-start zone is keep-out; once it is known, only that
zone is lifted.
"""

from __future__ import annotations

import math

import numpy as np

ZONE_COLOURS = ("red", "blue", "green", "yellow")
EXIT_CLUE_COLOURS = {1: "red", 2: "blue", 3: "green", 4: "yellow"}  # ExitClue.msg constants
KEEPOUT = 100  # OccupancyGrid value -> lethal in the keepout filter
FREE = 0


def zone_polygons(width: float, length: float, zone_size: float, corners: dict,
                  origin=(0.0, 0.0, 0.0)) -> dict[str, np.ndarray]:
    """Colour -> (4, 2) zone corners in map. corners maps 'bottom_left' etc. to a colour."""
    z = zone_size
    lower_left = {"bottom_left": (0.0, 0.0), "bottom_right": (width - z, 0.0),
                  "top_left": (0.0, length - z), "top_right": (width - z, length - z)}
    ox, oy, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    out = {}
    for corner, colour in corners.items():
        x0, y0 = lower_left[corner]
        local = np.array([(x0, y0), (x0 + z, y0), (x0 + z, y0 + z), (x0, y0 + z)])
        out[colour] = np.column_stack((ox + c * local[:, 0] - s * local[:, 1],
                                       oy + s * local[:, 0] + c * local[:, 1]))
    return out


def zone_center(polygon: np.ndarray) -> tuple[float, float]:
    cx, cy = polygon.mean(axis=0)
    return float(cx), float(cy)


def keepout_colours(start_zone: str, exit_zone: str | None) -> list[str]:
    """Zones the car must not enter: every non-start zone except the known exit."""
    if exit_zone == start_zone:
        exit_zone = None  # the start zone is never an exit
    return [c for c in ZONE_COLOURS if c != start_zone and c != exit_zone]


def _inside_convex(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    inside = np.ones(px.shape, dtype=bool)
    e1, e2 = poly[1] - poly[0], poly[2] - poly[1]
    sign = np.sign(e1[0] * e2[1] - e1[1] * e2[0])  # winding direction
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cross = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])
        inside &= sign * cross >= 0
    return inside


def keepout_mask(polygons: dict[str, np.ndarray], keepout: list[str], resolution: float,
                 margin: float = 0.5):
    """Rasterise the arena zones. Returns (grid int8 [rows, cols], origin_x, origin_y).

    Cells whose centre lies in a keep-out zone are KEEPOUT, all others FREE.
    The grid covers every zone plus `margin`, so it spans the whole arena.
    """
    pts = np.vstack(list(polygons.values()))
    x0, y0 = pts.min(axis=0) - margin
    x1, y1 = pts.max(axis=0) + margin
    cols = int(math.ceil((x1 - x0) / resolution))
    rows = int(math.ceil((y1 - y0) / resolution))
    xs = x0 + (np.arange(cols) + 0.5) * resolution
    ys = y0 + (np.arange(rows) + 0.5) * resolution
    px, py = np.meshgrid(xs, ys)
    grid = np.full((rows, cols), FREE, dtype=np.int8)
    for colour in keepout:
        grid[_inside_convex(px, py, polygons[colour])] = KEEPOUT
    return grid, float(x0), float(y0)
