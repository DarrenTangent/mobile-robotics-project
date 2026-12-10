"""Corner zones in the map frame, shared with the Mission Controller.

Zones use the Mission Controller's parameter format, so one file configures
both packages:

    <colour>_zone_bounds: [min_x, min_y, max_x, max_y]   # axis-aligned, metres, map frame
    <colour>_exit_pose:   [x, y, reference_yaw]          # optional exit goal point

The map frame comes from Mapping: origin at the start-zone centre, x axis
towards the `ahead` zone. Nothing about the exit is hardcoded: before the exit
is known every non-start zone is keep-out; once it is known only that zone is
lifted.
"""

from __future__ import annotations

import math

import numpy as np

ZONE_COLOURS = ("red", "blue", "green", "yellow")
EXIT_CLUE_COLOURS = {1: "red", 2: "blue", 3: "green", 4: "yellow"}  # ExitClue.msg constants
KEEPOUT = 100  # OccupancyGrid value -> lethal in the keepout filter
FREE = 0


# --------------------------------------------------------------------------- reading zones
def bounds_from_params(params: dict) -> dict[str, tuple[float, float, float, float]]:
    """Colour -> (min_x, min_y, max_x, max_y). Raises ValueError unless all four are valid."""
    out, problems = {}, []
    for colour in ZONE_COLOURS:
        b = params.get(f"{colour}_zone_bounds")
        if b is None or len(b) != 4 or not all(math.isfinite(float(v)) for v in b):
            problems.append(f"{colour}_zone_bounds missing or not 4 finite numbers")
            continue
        b = tuple(float(v) for v in b)
        if not (b[0] < b[2] and b[1] < b[3]):
            problems.append(f"{colour}_zone_bounds must be [min_x, min_y, max_x, max_y]")
            continue
        out[colour] = b
    if problems:
        raise ValueError("; ".join(problems))
    return out


def exit_poses_from_params(params: dict) -> dict[str, tuple[float, float, float]]:
    out = {}
    for colour in ZONE_COLOURS:
        p = params.get(f"{colour}_exit_pose")
        if p is not None and len(p) == 3 and all(math.isfinite(float(v)) for v in p):
            out[colour] = tuple(float(v) for v in p)
    return out


def zone_containing(bounds: dict, x: float, y: float) -> str | None:
    """The one zone containing (x, y), or None if it is in none or several (same rule as
    the Mission Controller, so both infer the same start zone)."""
    hits = [c for c, (x0, y0, x1, y1) in bounds.items() if x0 <= x <= x1 and y0 <= y <= y1]
    return hits[0] if len(hits) == 1 else None


def arena_center(bounds: dict) -> tuple[float, float]:
    b = np.array(list(bounds.values()))
    return float((b[:, 0].min() + b[:, 2].max()) / 2), float((b[:, 1].min() + b[:, 3].max()) / 2)


def exit_heading_range(bounds: dict, exit_pose) -> tuple[float, float]:
    """Headings the Mission Controller may use for this exit: the quadrant facing the
    exit corner (diagonal +- 45 deg)."""
    cx, cy = arena_center(bounds)
    diagonal = math.atan2(math.copysign(1.0, exit_pose[1] - cy), math.copysign(1.0, exit_pose[0] - cx))
    return diagonal - math.pi / 4, diagonal + math.pi / 4


# --------------------------------------------------------------------------- keep-out
def keepout_colours(start_zone: str, exit_zone: str | None) -> list[str]:
    """Zones the car must not enter: every non-start zone except the known exit."""
    if exit_zone == start_zone:
        exit_zone = None  # the start zone is never an exit
    return [c for c in ZONE_COLOURS if c != start_zone and c != exit_zone]


def keepout_mask(bounds: dict, keepout: list[str], resolution: float, margin: float = 0.5):
    """Rasterise the zones on their own grid. Returns (grid int8 [rows, cols], origin_x, origin_y).

    Cells whose centre lies in a keep-out zone are KEEPOUT, all others FREE.
    The grid spans every zone plus `margin`, so it covers the whole arena.
    """
    b = np.array(list(bounds.values()))
    x0, y0 = b[:, 0].min() - margin, b[:, 1].min() - margin
    x1, y1 = b[:, 2].max() + margin, b[:, 3].max() + margin
    cols = int(math.ceil((x1 - x0) / resolution))
    rows = int(math.ceil((y1 - y0) / resolution))
    grid = keepout_mask_on_grid(bounds, keepout, cols, rows, resolution, x0, y0)
    return grid, float(x0), float(y0)


def keepout_mask_on_grid(bounds: dict, keepout: list[str], width: int, height: int, resolution: float,
                         origin_x: float, origin_y: float, free: int = FREE) -> np.ndarray:
    """Rasterise the zones onto a given grid (e.g. the /map grid). int8 [height, width].

    `free` fills the other cells. On Foxy the mask is a second costmap static layer
    combined with use_maximum, so it uses -1 (unknown): unknown cells of the layer
    are skipped, so the mask never turns unknown map cells into free ones.
    """
    xs = origin_x + (np.arange(width) + 0.5) * resolution
    ys = origin_y + (np.arange(height) + 0.5) * resolution
    grid = np.full((height, width), free, dtype=np.int8)
    for colour in keepout:
        zx0, zy0, zx1, zy1 = bounds[colour]
        grid[np.ix_((ys >= zy0) & (ys <= zy1), (xs >= zx0) & (xs <= zx1))] = KEEPOUT
    return grid


# --------------------------------------------------------------------------- generating zones
def layout_zones(court_width: float, court_length: float, zone_size: float, start: str,
                 ahead: str, side: str, side_is_left: bool, ahead_along_long_wall: bool):
    """Zone bounds and exit poses in Mapping's map frame.

    Origin at the start-zone centre, x towards the `ahead` zone (on the same wall),
    `side` is the zone on the other wall next to the start, to the left (+y) or right.
    The fourth colour takes the diagonal corner.
    """
    colours = {start, ahead, side}
    if len(colours) != 3 or not colours <= set(ZONE_COLOURS):
        raise ValueError(f"start, ahead and side must be three different colours from {ZONE_COLOURS}")
    diagonal = next(c for c in ZONE_COLOURS if c not in colours)
    along, across = (court_length, court_width) if ahead_along_long_wall else (court_width, court_length)
    dx, dy = along - zone_size, (across - zone_size) * (1 if side_is_left else -1)
    centres = {start: (0.0, 0.0), ahead: (dx, 0.0), side: (0.0, dy), diagonal: (dx, dy)}
    h = zone_size / 2
    bounds = {c: (round(x - h, 4), round(y - h, 4), round(x + h, 4), round(y + h, 4)) for c, (x, y) in centres.items()}
    cx, cy = dx / 2, dy / 2
    exits = {c: (x, y, round(math.atan2(y - cy, x - cx), 4)) for c, (x, y) in centres.items() if c != start}
    return bounds, exits


# The room (organisers' layout, seen from above): red bottom-left, yellow along the
# short wall (6.38 m) from red, green along the long wall (9.72 m), blue the far corner.
# Corner of each colour as (along the short wall, along the long wall), 0 or 1.
ROOM_CORNERS = {"red": (0, 0), "yellow": (1, 0), "green": (0, 1), "blue": (1, 1)}


def room_axes(start: str, facing: str = "short", corners: dict = ROOM_CORNERS):
    """layout_zones arguments for a start in any corner of the room.

    The car starts at `start`'s centre, which is (0,0), and +x points along the
    `facing` wall ("short" or "long") to the neighbouring zone. Returns
    (ahead, side, side_is_left, ahead_along_long_wall).
    """
    if start not in corners:
        raise ValueError(f"start must be one of {sorted(corners)}")
    if facing not in ("short", "long"):
        raise ValueError("facing must be 'short' or 'long'")
    sx, sy = corners[start]
    by_corner = {v: c for c, v in corners.items()}
    short_nb, long_nb = by_corner[(1 - sx, sy)], by_corner[(sx, 1 - sy)]
    ahead, side = (short_nb, long_nb) if facing == "short" else (long_nb, short_nb)
    u = [a - b for a, b in zip(corners[ahead], corners[start])]   # +x in room axes
    v = [a - b for a, b in zip(corners[side], corners[start])]    # towards the side zone
    side_is_left = u[0] * v[1] - u[1] * v[0] > 0                  # side lies at +90 deg from +x
    return ahead, side, side_is_left, facing == "long"


def zones_param_file(bounds: dict, exits: dict, comment: str = "") -> str:
    """A ROS 2 parameter file any node can load (wildcard node name)."""
    lines = ["# Corner zones in the map frame (origin: start-zone centre, x towards the ahead zone).",
             "# Same keys as mission_control; load this file into both packages."]
    if comment:
        lines += [f"# {line}" for line in comment.splitlines()]
    lines += ["/**:", "  ros__parameters:"]
    for c in ZONE_COLOURS:
        lines.append(f"    {c}_zone_bounds: [{', '.join(f'{v:.3f}' for v in bounds[c])}]")
    for c in ZONE_COLOURS:
        if c in exits:
            lines.append(f"    {c}_exit_pose: [{', '.join(f'{v:.3f}' for v in exits[c])}]")
    return "\n".join(lines) + "\n"
