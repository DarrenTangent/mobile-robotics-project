"""Corner zones in the map frame, shared with the Mission Controller.

Zones use the Mission Controller's parameter format, so one file configures
both packages:

    <colour>_zone_bounds: [min_x, min_y, max_x, max_y]   # axis-aligned, metres, map frame
    <colour>_exit_pose:   [x, y, reference_yaw]          # optional exit goal point

The map frame comes from Mapping (mapping_package/config/arena.yaml) and is
fixed to the court, whichever zone the car starts in: origin at the court
corner inside the red zone, +x along the short wall from red to yellow, +y
along the long wall from red to green. The start zone is a separate choice
(drawn on the day); the exit is one of the other three. Nothing about the exit
is hardcoded: before the exit is known every non-start zone is keep-out; once
it is known only that zone is lifted.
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
# The court seen from above in Mapping's map frame: red at the origin corner, yellow
# along the short wall (+x), green along the long wall (+y), blue the far corner.
# Corner of each colour as (x side, y side), 0 = at the origin's wall, 1 = opposite.
ROOM_CORNERS = {"red": (0, 0), "yellow": (1, 0), "green": (0, 1), "blue": (1, 1)}
COURT_X, COURT_Y = 6.38, 9.72   # m: short wall (red -> yellow), long wall (red -> green)
ZONE_X, ZONE_Y = 0.76, 1.07     # m: zone sheet along x and along y (ASSUMED: long side along the long wall)


def court_zones(court_x: float = COURT_X, court_y: float = COURT_Y, zone_x: float = ZONE_X,
                zone_y: float = ZONE_Y, corners: dict = ROOM_CORNERS):
    """Zone bounds and exit poses in Mapping's map frame (fixed to the court).

    Each zone is a zone_x by zone_y rectangle in its corner of the court_x by court_y
    court. Every zone gets an exit pose at its centre, with the reference yaw pointing
    from the court centre to it (into the corner); the start zone, chosen separately,
    is never used as an exit.
    """
    if not (0 < 2 * zone_x <= court_x and 0 < 2 * zone_y <= court_y):
        raise ValueError("zones must be positive and two of them must fit along each wall")
    bounds = {}
    for c, (i, j) in corners.items():
        x0 = 0.0 if i == 0 else court_x - zone_x
        y0 = 0.0 if j == 0 else court_y - zone_y
        bounds[c] = (round(x0, 4), round(y0, 4), round(x0 + zone_x, 4), round(y0 + zone_y, 4))
    cx, cy = court_x / 2, court_y / 2
    exits = {}
    for c, (x0, y0, x1, y1) in bounds.items():
        x, y = round((x0 + x1) / 2, 4), round((y0 + y1) / 2, 4)
        exits[c] = (x, y, round(math.atan2(y - cy, x - cx), 3))  # as written to the file
    return bounds, exits


def start_pose(bounds: dict, colour: str, facing: str = "short") -> tuple[float, float, float]:
    """Default start pose for a car in `colour`'s zone: the zone centre, facing along the
    `facing` wall ("short": +-x, "long": +-y) towards the neighbouring zone. For red that
    is (0.38, 0.535, 0.0): facing +x, towards yellow. The organisers give the real start
    heading on the day."""
    if facing not in ("short", "long"):
        raise ValueError("facing must be 'short' or 'long'")
    x0, y0, x1, y1 = bounds[colour]
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    cx, cy = arena_center(bounds)
    if facing == "short":
        yaw = 0.0 if x < cx else math.pi
    else:
        yaw = math.pi / 2 if y < cy else -math.pi / 2
    return round(x, 4), round(y, 4), yaw


def zones_param_file(bounds: dict, exits: dict, comment: str = "") -> str:
    """A ROS 2 parameter file any node can load (wildcard node name)."""
    lines = ["# Corner zones in Mapping's map frame, fixed to the court whatever the start zone:",
             "# origin at the court corner inside red, +x along the short wall to yellow,",
             "# +y along the long wall to green.",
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
